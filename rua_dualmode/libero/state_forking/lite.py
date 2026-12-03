"""Real, bounded recovery interventions at a strictly restored LIBERO-Plus boundary."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import json
import time

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, REV, fingerprint
from rua_dualmode.libero.benchmark.libero_plus.episode import run_episode
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import native_chunk
from rua_dualmode.libero.benchmark.libero_plus.rpc import PolicyDeadline
from rua_dualmode.libero.state_forking import native as native
from rua_dualmode.router.array_digest import digest
from rua_dualmode.libero.state_forking.libero_plus import inspect_fork, preserved_rng

ARMS = ("A0", "A1", "A2", "A3", "A4", "A5", "TA")
DESIGN = "plus-lite-counterfactual-v1"


def write_json(path, row):
    with path.open("x") as file:
        json.dump(row, file, allow_nan=False, indent=2)


def base_contract(identity):
    return {k: v for k, v in identity.items() if not k.startswith("adapter")}


def start_digest(meta):
    return fingerprint({
        "instance": meta["context"]["identity"], "tick": meta["step"],
        "host": meta["host_signatures"], "public": meta["public_signatures"],
        "past_public": meta["past_view_signatures"], "actions": meta["causal_history_sha256"],
        "xml": meta["model_xml_sha256"], "engine": meta["mujoco_version"],
        "state_flag": meta["mujoco_state_flag"], "seed": meta["seed"],
    })


def design(meta, suffix_identity, *, option_steps=32, program_calls=8, suffix_steps=8,
           replan_steps=2):
    if option_steps not in (32, 64, 128):
        raise ValueError("Expected a 32, 64 or 128 step option limit")
    if type(program_calls) is not int or not 1 <= program_calls <= 32:
        raise ValueError("Expected 1..32 program calls")
    if type(suffix_steps) is not int or suffix_steps < 8:
        raise ValueError("A nonterminal option needs at least one native chunk in reserve")
    if type(replan_steps) is not int or not 1 <= replan_steps < 8:
        raise ValueError("The frequent-replan control must reobserve within the eight-step chunk")
    source = meta["context"]["source_policy"]
    if source is None or base_contract(source) != base_contract(suffix_identity):
        raise ValueError("Unknown or different frozen native continuation")
    remaining = meta["context"]["remaining_wall_s"]
    if not (0 < remaining <= CFG["wall_budget_s"]):
        raise ValueError("Invalid captured wall horizon")
    budget = meta["context"]["spec"]["max_ticks"] - meta["step"]
    if budget <= suffix_steps:
        raise ValueError("No room for a local correction plus the reserved native continuation")
    return {
        "version": DESIGN, "libero_revision": REV, "base": base_contract(suffix_identity),
        "restore": "native.restore_public_start", "harness_revision": CFG["harness_revision"],
        "perception": CFG["perception"], "camera_control_hz": meta["control_hz"],
        "start_hash": start_digest(meta), "fork_manifest_sha256": fingerprint(meta),
        "tick_budget": budget, "wall_budget_s": remaining, "option_steps": option_steps,
        "program_calls": program_calls, "suffix_steps": suffix_steps, "replan_steps": replan_steps,
        "official_predicate": "scored_plus_step_done_and_final_check_success",
        "first_proposal": "genuine native call in each arm, compare 8x7 byte-for-byte",
    }


def _cheap_prefix(world, policy, arm, first, limit, stride, emit):
    before = len(world.history)
    if arm == "A1":
        sign = world.history[-1][-1] if before else -1.0
        if sign not in (-1, 1):
            raise ValueError("Cannot infer previous signed gripper command")
        command = np.array([0.] * 6 + [sign], dtype=np.float32)
        world.control_source = {"mode":"HOLD","request_id":None}
        emit({"tick": before, "arm": arm, "hold_command": command.tolist(), "requested_ticks": limit,
              "mono_s":time.monotonic()})
        for _ in range(limit):
            if world.done or time.monotonic() >= world.deadline:
                break
            world.step(command)
        return
    chunk = first
    while len(world.history) - before < limit and not world.done and time.monotonic() < world.deadline:
        tick = len(world.history)
        if chunk is None:
            chunk = native_chunk(policy.act(world.observation(), world.history[-24:]))
        width = min(stride, before + limit - tick)
        rid = policy.calls[-1].get("id") if policy.calls else None
        world.control_source = {"mode":"REPLAN","request_id":rid}
        emit({"tick": tick, "arm": arm, "native_proposal": chunk.tolist(), "prefix_length": width,
              "request_id":rid, "mono_s":time.monotonic()})
        for action in chunk[:width]:
            if world.done or time.monotonic() >= world.deadline:
                break
            world.step(action)
        chunk = None


def _lite_prefix(world, policy, arm, branch, protocol, make_lite, teacher, record_decision, emit):
    turns = []
    world.agent_has_native_suffix = True
    harness = make_lite(world, branch, protocol)
    try:
        for index in range(protocol["program_calls"]):
            if world.done or time.monotonic() >= world.deadline:
                break
            tick = len(world.history)
            if hasattr(harness, "capture_decision"):
                harness.capture_decision(index)
            obs = world.observation()
            history = world.history[-24:]
            decision_start = time.monotonic()
            if arm == "TA":
                program = teacher.decide(branch, obs, history, turns, world.deadline)
            elif arm == "A3":
                program = teacher(obs, history, turns)
            else:
                program = policy.lite(obs, history, turns)
            decision_end = time.monotonic()
            request = policy.calls[-1] if arm == "A4" and policy.calls else {}
            if arm == "A4" and hasattr(policy, "recovery_request"):
                request = policy.recovery_request
            world.control_source = {"mode":{"TA":"TEACHER","A3":"GEOMETRY","A4":"AGENT"}[arm],
                                    "turn":index,"request_id":request.get("id")}
            if time.monotonic() >= world.deadline:
                raise PolicyDeadline("Local decision exceeded the episode deadline")
            record_decision(branch, index, obs, history, turns, program)
            error = (policy.calls[-1].get("representation_error") if
                     arm=="A4" and policy.identity.get("adapter_variant") in ("S5","S6","S7","S8","S7P","S6PX","S7PX","S8PX") else None)
            tool_start = time.monotonic()
            receipt = harness.step(program) if error is None else harness.step(program,representation_error=error)
            tool_end = time.monotonic()
            after = len(world.history)
            if receipt["steps"] != after - tick:
                raise ValueError("Lite receipt contradicts live control tick count")
            emit({"turn":index,"tick":tick,"after_tick":after,"program":program,"receipt":receipt,
                  "model_program":request.get("raw_program",program),"request_id":request.get("id"),
                  "decision_start_mono_s":decision_start,"decision_end_mono_s":decision_end,
                  "start_mono_s":tool_start,"end_mono_s":tool_end})
            turns.append({"program": program, "receipt": receipt})
            if receipt["finished"]:
                break
    finally:
        harness.close()
    return len(turns)


def _full_prefix(world, policy, branch, protocol, make_full, emit):
    turns = []
    episode_limit = world.tick_limit
    world.agent_has_native_suffix = True
    world.tick_limit = min(len(world.history) + protocol["option_steps"],
                           episode_limit - protocol["suffix_steps"])
    try:
        harness = make_full(world, branch)
        try:
            for index in range(protocol["program_calls"]):
                if world.done or len(world.history) == world.tick_limit or time.monotonic() >= world.deadline:
                    break
                tick = len(world.history)
                visible = turns if len(turns) <= 5 else turns[:1] + turns[-4:]
                decision_start = time.monotonic()
                program = policy.agent(world.observation(), visible[:-1], visible[-1:])
                decision_end = time.monotonic()
                rid = policy.calls[-1].get("id") if policy.calls else None
                world.control_source = {"mode":"FULL","request_id":rid,"turn":index}
                if time.monotonic() >= world.deadline:
                    raise PolicyDeadline("Full agent exceeded the episode deadline")
                try:
                    if not program.strip():
                        raise SyntaxError("Missing Python program")
                    ast.parse(program)
                except (SyntaxError, ValueError) as exc:
                    feedback, finished, images = str(exc), False, []
                else:
                    feedback, finished = harness.execute(program, world.deadline)
                    images = harness.feedback_images
                turn = {"program": program, "feedback": feedback[-8000:]}
                if images:
                    turn["images"] = images
                turns.append(turn)
                emit({"turn": index, "tick": tick, "after_tick": len(world.history), **turn,
                      "finished": finished, "request_id":rid, "decision_start_mono_s":decision_start,
                      "decision_end_mono_s":decision_end, "start_mono_s":decision_end, "end_mono_s":time.monotonic()})
                if finished:
                    break
        finally:
            harness.close()
    finally:
        world.tick_limit = episode_limit
    return len(turns)


def _simulate(world, policy, arm, branch, protocol, *, make_lite, teacher, record_decision,
              make_full, hold_steps, replan_duration, emit_option, emit_suffix):
    """One policy object serves every model request, including the native suffix."""
    tick = len(world.history)
    end_tick = world.tick_limit
    started = time.monotonic()
    deadline = started + protocol["wall_budget_s"]
    world.deadline = policy.deadline = deadline
    call_index = len(policy.calls)
    proposal = native_chunk(policy.act(world.observation(), world.history[-24:]))
    proposal_s = time.monotonic() - started
    (request,) = policy.calls[call_index:]
    if request["mode"] != "ACT" or not request["ok"]:
        raise ValueError("Missing boundary ACT")
    np.save(branch / "native_start.npy", proposal, allow_pickle=False)
    before = world.observation().proprio.copy()
    option_start = time.monotonic()
    option_calls = 0
    option_expired = None
    limit = min(protocol["option_steps"], end_tick - tick - protocol["suffix_steps"])
    try:
        if arm in ("A1", "A2"):
            requested = hold_steps if arm == "A1" else replan_duration
            count = limit if requested is None else min(limit, requested)
            _cheap_prefix(world, policy, arm, proposal, count, protocol["replan_steps"], emit_option)
        elif arm in ("A3", "A4", "TA"):
            option_calls = _lite_prefix(world, policy, arm, branch, protocol,
                                        make_lite, teacher, record_decision, emit_option)
        elif arm == "A5":
            option_calls = _full_prefix(world, policy, branch, protocol, make_full, emit_option)
    except PolicyDeadline as exc:
        option_expired = str(exc)
    end_option = len(world.history)
    option_end = time.monotonic()
    option_elapsed = option_end - option_start
    used = end_option - tick
    if world.tick_limit != end_tick or not 0 <= used <= limit:
        raise ValueError("Option changed the task horizon or exceeded its physical limit")
    handoff = {
        "tick": end_option, "proprio": world.observation().proprio.tolist(),
        "eef_delta_m": (world.observation().proprio[:3] - before[:3]).tolist(),
        "gripper_qpos_delta": (world.observation().proprio[-2:] - before[-2:]).tolist(),
        "physics_hash": world.physics_key(), "done": bool(world.done),
    }
    # A0 consumes its actual fork proposal. Every other branch requests native actions
    # again after its option, even when the option had zero physical steps.
    suffix = run_episode(world, policy, "B0", None, wall_s=max(0.0, deadline - time.monotonic()),
                         first_act_chunk=proposal if arm == "A0" else None, log=emit_suffix)
    elapsed = time.monotonic() - started
    if suffix["reason"] in {"policy_error", "infrastructure_error"}:
        raise RuntimeError(f"Incomplete native continuation: {suffix['error']}")
    official = bool(world.bench._env.check_success())
    scorer_time = time.monotonic()
    if official != bool(suffix["success"]):
        raise ValueError("Official terminal predicate differs from scored Plus step")
    if used + suffix["ticks"] != len(world.history) - tick or len(world.history) > end_tick:
        raise ValueError("Physical intervention and suffix do not account for all ticks")
    np.save(branch / "executed_actions.npy", np.asarray(world.history[tick:]).reshape(-1, 7),
            allow_pickle=False)
    return {
        "success": official, "official_final_success": official, "reason": suffix["reason"],
        "episode_start_mono_s":started, "option_start_mono_s":option_start, "option_end_mono_s":option_end,
        "scorer_mono_s":scorer_time,
        "first_proposal_sha256": digest(proposal), "first_proposal_s": proposal_s,
        "first_proposal_request": request, "policy_instance": policy.instance, "policy": policy.identity,
        "ticks": len(world.history) - tick, "option_ticks": used, "option_calls": option_calls,
        "option_wall_s": option_elapsed, "option_deadline_error": option_expired,
        "requested_hold_steps": hold_steps if arm == "A1" else None, "handoff": handoff,
        **({"requested_replan_steps": replan_duration} if replan_duration is not None and arm=="A2" else {}),
        "suffix_ticks": suffix["ticks"], "suffix_elapsed_s": suffix["elapsed_s"],
        "suffix_chunks": suffix["executed_chunks"], "wall_s": elapsed,
        "policy_calls": policy.calls[call_index:],
    }


def evaluate_arm(path, out, spec, arm, policy, world_factory, *, option_steps=32,
                 program_calls=8, suffix_steps=8, replan_steps=2, hold_steps=None, replan_duration=None,
                 record_world=None, make_lite=None, teacher=None, teacher_identity=None,
                 record_decision=None, make_full=None):
    """Publish result.json only after restore, budget and official outcome checks succeed."""
    if arm not in ARMS:
        raise ValueError("Unknown arm")
    if hold_steps is not None and (type(hold_steps) is not int or not 0 <= hold_steps <= option_steps):
        raise ValueError("Matched hold must be within option budget")
    if replan_duration is not None and (type(replan_duration) is not int or not 0 <= replan_duration <= option_steps):
        raise ValueError("Matched replan duration must lie within the physical option budget")
    meta = inspect_fork(path, spec)
    protocol = design(meta, policy.identity, option_steps=option_steps, program_calls=program_calls,
                      suffix_steps=suffix_steps, replan_steps=replan_steps)
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "design.json", protocol)
    start = time.monotonic()
    try:
        with preserved_rng():
            def make_world(loaded):
                if loaded != meta:
                    raise ValueError("Fork changed before reconstruction")
                return world_factory(spec, out)
            world = native.restore_public_start(path, world_factory=make_world,
                                                audit_path=out / "restore-proof.json")
            try:
                if world.spec.identity != spec.identity or world.tick_limit != spec.max_ticks:
                    raise ValueError("Restored perturbation or official horizon differs")
                setup_s = time.monotonic() - start
                recording = nullcontext() if record_world is None else record_world(world, out)
                with (recording, (out / "option_events.jsonl").open("x", buffering=1) as opt,
                      (out / "suffix_events.jsonl").open("x", buffering=1) as tail):
                    def emit(file, row):
                        file.write(json.dumps(row, allow_nan=False) + "\n")
                    result = _simulate(
                        world, policy, arm, out, protocol, make_lite=make_lite, teacher=teacher,
                        make_full=make_full, record_decision=record_decision, hold_steps=hold_steps, replan_duration=replan_duration,
                        emit_option=lambda r: emit(opt, r), emit_suffix=lambda r: emit(tail, r),
                    )
            finally:
                world.close()
        row = {
            **result, "purpose": "state_fork", "arm": arm, "instance": spec.key,
            "original_task": spec.original_task, "suite": spec.suite,
            "split": meta["context"]["split"], "stage": meta["context"]["stage"],
            "perturbation": spec.category, "difficulty": spec.difficulty, "tick": meta["step"],
            "state_hash": protocol["start_hash"], "design_sha256": fingerprint(protocol),
            "fork": str(path.resolve()), "tick_budget": protocol["tick_budget"],
            "wall_budget_s": protocol["wall_budget_s"], "restore_wall_s": setup_s,
            "end_to_end_s": time.monotonic() - start,
            "teacher": teacher_identity if arm in {"A3","TA"} else None,
        }
        write_json(out / "result.json", row)
        return row
    except Exception as exc:
        write_json(out / "interrupted.json", {"arm": arm, "instance": spec.key, "tick": meta["step"],
                                              "start_hash": protocol["start_hash"],
                                              "error": repr(exc), "elapsed_s": time.monotonic() - start})
        raise
