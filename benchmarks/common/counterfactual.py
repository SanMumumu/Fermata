"""Experiment 1: same-state failure-cut five-branch counterfactual evaluation.

For every (task, initial state) the ACT mode is rolled out until the public kinematic
monitor fires (or ``--cut-step`` is reached).  The full simulator state at that *failure
cut* is snapshotted, and five branches are continued from the bit-identical state:

=================  =====================================================================
``act_continue``   B0  ACT keeps running, no intervention (control).
``reset_act``      B1  canonical manifold reset (``canonical_handoff_reset``) then ACT.
``fixed_program``  B2  fixed scripted harness program, reset, then ACT.
``agent_act``      B3  same backbone in Agent mode (Code LoRA on), harness execution,
                       reset, then ACT (adapter disabled).
``router``         B4  State Forking Router picks B0 or B3 from pre-dispatch public features.
=================  =====================================================================

Each branch shares the same remaining control budget so the comparison is matched.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.common.adapter import PublicObservation, SimEnvAdapter
from benchmarks.common.policy import DualModePolicy, KinematicFailureMonitor, LinearStateForkingRouter

BRANCHES = ("act_continue", "reset_act", "fixed_program", "agent_act", "router")


def _act_until(env: SimEnvAdapter, policy: DualModePolicy, obs: PublicObservation, stop_step: int,
               monitor: KinematicFailureMonitor | None = None) -> tuple[PublicObservation, dict[str, Any]]:
    info: dict[str, Any] = {"triggered": False, "reason": None}
    while obs.step < stop_step and not env.success():
        chunk = policy.act(obs)
        obs = env.step_action_chunk(chunk)
        if monitor is not None:
            info = monitor.update(obs, chunk)
            if info["triggered"]:
                break
    return obs, info


def _agent_intervention(env: SimEnvAdapter, policy: DualModePolicy, obs: PublicObservation,
                        signal: dict[str, Any], budget: int, max_rounds: int) -> dict[str, Any]:
    used, rounds = 0, []
    for _ in range(max_rounds):
        if env.success() or used >= budget:
            break
        decision = policy.agent(obs, signal)
        receipt = env.execute_agent_decision(decision, budget - used)
        used += int(receipt.get("controls", 0))
        rounds.append({"decision": decision, "receipt": receipt})
        obs = env.public_observation()
        if receipt.get("return_act"):
            break
    return {"controls": used, "rounds": rounds}


def run_branch(env: SimEnvAdapter, policy: DualModePolicy, branch: str, state: Any, task: str,
               horizon: int, signal: dict[str, Any], router: LinearStateForkingRouter | None,
               features: np.ndarray, *, agent_budget: int, agent_rounds: int,
               reset_mode: str) -> dict[str, Any]:
    obs = env.restore(state)
    t0 = time.time()
    record: dict[str, Any] = {"branch": branch, "start_step": obs.step}
    chosen = branch
    if branch == "router":
        if router is None:
            raise ValueError("The router branch needs --router <head.json>")
        adv = router.advantage(features)
        chosen = "agent_act" if adv > router.threshold else "act_continue"
        record.update(router_advantage=adv, router_choice=chosen)
    if chosen == "reset_act":
        record["reset"] = env.canonical_reset(reset_mode)
    elif chosen == "fixed_program":
        program = env.fixed_program(task)
        if program is None:
            record["skipped"] = "adapter provides no fixed program"
        else:
            record["intervention"] = env.execute_agent_decision(program, agent_budget)
            record["reset"] = env.canonical_reset(reset_mode)
    elif chosen == "agent_act":
        record["intervention"] = _agent_intervention(env, policy, env.public_observation(), signal,
                                                     agent_budget, agent_rounds)
        if not env.success():
            record["reset"] = env.canonical_reset(reset_mode)
    obs, _ = _act_until(env, policy, env.public_observation(), horizon)
    record.update(success=bool(env.success()), end_step=obs.step, seconds=time.time() - t0)
    return record


def evaluate_case(env: SimEnvAdapter, policy: DualModePolicy, task: str, init_state: int, *,
                  branches: tuple[str, ...], router: LinearStateForkingRouter | None,
                  cut_step: int | None, seed: int, agent_budget: int, agent_rounds: int,
                  reset_mode: str, monitor_kwargs: dict[str, Any]) -> dict[str, Any]:
    horizon = env.max_steps(task)
    obs = env.reset(task, init_state, seed)
    monitor_kwargs = {"embodiment": env.embodiment, **monitor_kwargs}
    monitor = KinematicFailureMonitor(step_limit=horizon, **monitor_kwargs)
    obs, info = _act_until(env, policy, obs, cut_step if cut_step is not None else horizon, monitor)
    case: dict[str, Any] = {"task": task, "init_state": init_state, "seed": seed, "cut_step": obs.step,
                            "monitor_reason": info.get("reason")}
    if env.success():
        case.update(status="act_succeeded_before_cut", branches={})
        return case
    if not info.get("triggered") and cut_step is None:
        case.update(status="no_failure_cut", branches={})
        return case
    state = env.snapshot()
    features = monitor.features()
    signal = {"reason": info.get("reason") or "cut_step", "features": {k: float(v) for k, v in info.get("features", {}).items()}}
    case["status"] = "forked"
    case["branches"] = {b: run_branch(env, policy, b, state, task, horizon, signal, router, features,
                                      agent_budget=agent_budget, agent_rounds=agent_rounds,
                                      reset_mode=reset_mode) for b in branches}
    return case


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    forked = [r for r in rows if r.get("status") == "forked"]
    out: dict[str, Any] = {"cases": len(rows), "forked": len(forked)}
    for b in BRANCHES:
        vals = [r["branches"][b]["success"] for r in forked if b in r["branches"]]
        if vals:
            out[f"{b}_success_rate"] = float(np.mean(vals))
            out[f"{b}_n"] = len(vals)
    return out


def write_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
