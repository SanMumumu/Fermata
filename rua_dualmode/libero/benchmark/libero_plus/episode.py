"""Shared episode loop for native evaluation, deployment and both forced fork arms."""

from __future__ import annotations

import ast
from dataclasses import asdict
import time

from rua_dualmode.libero.benchmark.libero_plus.config import CFG
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import native_chunk
from rua_dualmode.libero.benchmark.libero_plus.rpc import PolicyDeadline, PolicyError
from rua_dualmode.router.adaptive import AdaptiveSelector, temporal_features
from rua_dualmode.libero.state_forking.dispatch import decision_history


def run_episode(
    world,
    policy,
    baseline,
    make_harness,
    *,
    head=None,
    wall_s=CFG["wall_budget_s"],
    couple=None,
    log=lambda row: None,
    at_boundary=None,
    after_first_option=None,
    first_act_chunk=None,
    option_tick_cap=None,
):
    start = time.monotonic()
    if first_act_chunk is not None:
        if baseline != "B0":
            raise ValueError("Only the forced ACT arm can consume the fork proposal")
        first_act_chunk = native_chunk(first_act_chunk).copy()
    world.deadline = policy.deadline = start + wall_s
    start_tick = len(world.history)
    episode_tick_limit = world.tick_limit
    if option_tick_cap is not None and (
        baseline != "B2" or type(option_tick_cap) is not int or option_tick_cap <= 0
        or episode_tick_limit - start_tick <= 8
    ):
        raise ValueError("A capped recovery option requires a positive cap and room for an OFT suffix")
    calls_start = len(policy.calls)
    router = AdaptiveSelector(baseline, head)
    harness = None
    turns, decisions, modes = [], [], []
    interventions = chunks = executed_chunks = 0
    reason, detail = "tick_budget", None
    first_option_end = None
    agent_wall = 0.0
    agent_start = None
    try:
        while not world.done and len(world.history) < world.tick_limit:
            if time.monotonic() >= world.deadline:
                reason = "wall_budget"
                break
            tick = len(world.history)
            obs = world.observation()
            prior = decision_history(world.boundary_observations)
            reused_fork_proposal = first_act_chunk is not None
            proposal = first_act_chunk
            first_act_chunk = None
            x = None

            def propose():
                nonlocal chunks
                values = native_chunk(policy.act(obs, world.history[-24:]))
                chunks += 1
                return values if couple is None else couple(world, obs, values)

            if at_boundary is not None and not router.used:
                at_boundary(world)
            if not router.used and (baseline == "R244" or (baseline in {"B4","T284"} and head is not None and tick)):
                proposal = propose()
                x = temporal_features(world.spec.instruction, prior, proposal, world.history, tick)
            decision = router.decide(prior, world.history, x)
            if not modes or modes[-1] != decision.mode:
                modes.append(decision.mode)
            decisions.append({"tick": tick, "mono_s": time.monotonic(), **asdict(decision)})
            log({"decision": decisions[-1]})
            if decision.mode == "ACT":
                chunk = propose() if proposal is None else proposal
                request_id = policy.calls[-1].get("id") if policy.calls else None
                world.control_source = {"mode": "ACT", "request_id": request_id}
                log(
                    {
                        "tick": tick, "mono_s": time.monotonic(), "request_id": request_id,
                        "native_proposal": chunk.tolist(),
                        "reused_fork_proposal": reused_fork_proposal,
                    }
                )
                used = 0
                for action in chunk:
                    if (
                        world.done
                        or len(world.history) >= world.tick_limit
                        or time.monotonic() >= world.deadline
                    ):
                        break
                    world.step(action)
                    used += 1
                executed_chunks += int(used > 0)
                if first_option_end is None:
                    first_option_end = len(world.history)
                    if after_first_option is not None:
                        after_first_option(world)
            else:
                agent_start = time.monotonic()
                if harness is None:
                    world.agent_has_native_suffix = baseline != "B1"
                    if option_tick_cap is not None:
                        world.tick_limit = min(tick + option_tick_cap, episode_tick_limit - 8)
                    harness = make_harness(world)
                    interventions += 1
                visible = turns if len(turns) <= 5 else turns[:1] + turns[-4:]
                code = policy.agent(obs, visible[:-1], visible[-1:])
                world.control_source = {"mode": "FULL", "request_id": policy.calls[-1].get("id") if policy.calls else None,
                                        "turn": len(turns)}
                if time.monotonic() >= world.deadline:
                    reason = "wall_budget"
                    break
                images = []
                try:
                    if not code.strip():
                        raise SyntaxError("Missing Python program")
                    ast.parse(code)
                except (SyntaxError, ValueError) as exc:
                    feedback, finished = str(exc), False
                else:
                    feedback, finished = harness.execute(code, world.deadline)
                    images = getattr(harness, "feedback_images", [])
                turns.append({"program": code, "feedback": feedback[-8000:]})
                if images:
                    turns[-1]["images"] = images
                physical_limit = option_tick_cap is not None and len(world.history) >= world.tick_limit
                outcome = router.after_program(finished, physical_limit=physical_limit)
                if option_tick_cap is not None and outcome != "feedback":
                    world.tick_limit = episode_tick_limit
                log({"tick": tick, **turns[-1], "outcome": outcome, "after_tick": len(world.history)})
                agent_wall += time.monotonic() - agent_start
                agent_start = None
                if outcome != "feedback" and first_option_end is None:
                    first_option_end = len(world.history)
                    if after_first_option is not None:
                        after_first_option(world)
                if router.finished:
                    reason = outcome
                    break
        if world.done:
            reason = "success"
        elif time.monotonic() >= world.deadline:
            reason = "wall_budget"
    except PolicyDeadline as exc:
        reason, detail = "wall_budget", str(exc)
    except PolicyError as exc:
        reason, detail = "policy_error", str(exc)
    except (RuntimeError, OSError, ValueError) as exc:
        reason, detail = "infrastructure_error", repr(exc)
    finally:
        if option_tick_cap is not None:
            world.tick_limit = episode_tick_limit
        if agent_start is not None:
            agent_wall += time.monotonic() - agent_start
        if harness is not None:
            harness.close()
    calls = policy.calls[calls_start:]
    return {
        "instance": world.spec.key,
        "identity": world.spec.identity,
        "baseline": baseline,
        "original": f"{world.spec.suite}/{world.spec.original_task}",
        "category": world.spec.category,
        "subtype": world.spec.subtype,
        "difficulty": world.spec.difficulty,
        "success": world.done,
        "reason": reason,
        "error": detail,
        "elapsed_s": time.monotonic() - start,
        "start_tick": start_tick,
        "ticks": len(world.history) - start_tick,
        "tick_budget": world.tick_limit - start_tick,
        "wall_budget_s": wall_s,
        "modes": modes,
        "first_option_ticks": (first_option_end if first_option_end is not None else len(world.history))
        - start_tick,
        "chunks": chunks,
        "executed_chunks": executed_chunks,
        "interventions": interventions,
        "agent_requests": router.requests,
        "agent_strict_success": bool(getattr(harness, "finish_at_goal", False)),
        "agent_wall_s": agent_wall,
        "agent_inference_s": sum(c.get("inference_s", 0.0) for c in calls if c["mode"] == "AGENT"),
        "agent_tokens": sum(c.get("tokens", 0) for c in calls),
        "tool_s": getattr(harness, "tool_time_s", 0.0),
        "perception_s": getattr(harness, "perception_s", 0.0),
        "decisions": decisions,
        "policy_calls": calls,
    }
