"""Plus metadata on native persistent snapshots and common-continuation paired returns."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict
import json
import random
import sys
import time

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, MATRIX, REV, fingerprint
from rua_dualmode.libero.benchmark.libero_plus.episode import run_episode
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import native_chunk
from rua_dualmode.libero.state_forking import native as native
from rua_dualmode.router.adaptive import temporal_features
from rua_dualmode.router.common_suffix import option_return
from rua_dualmode.libero.state_forking.coupled_native import CommonChunks
from rua_dualmode.libero.state_forking.dispatch import decision_history

STAGES = ("reset", "early_execution", "contact_grasp", "transport", "placement", "recovery_boundary")


def split_for(suite, original):
    # Keep every static perturbation, prefix and branch of a base task together.
    bucket = int(fingerprint(["-".join(("plus", "base", "task", "v1")), suite, original])[:8], 16) % 10
    return "train" if bucket < 6 else ("dev" if bucket < 8 else "test")


def protocol(identity, *, option_tick_cap=None):
    design = {
        "version": "plus-pair-v2",
        "benchmark_revision": REV,
        "policy": identity,
        "suffix": "B0",
        "agent_requests": CFG["max_option_requests"],
        "horizons": MATRIX["max_ticks"],
        "wall_s": CFG["wall_budget_s"],
        "time_weight": MATRIX["time_weight"],
        "control_hz": 20,
        "wall_budget_origin": "remaining_at_capture",
        "proposal_accounting": "one fork ACT request, full client wall time charged once to each arm",
        "split": "-".join(("plus", "base", "task", "v1")),
        "coupling": "state-and-public-input-v1",
        "harness_revision": CFG["harness_revision"],
        "perception": CFG["perception"],
    }
    if option_tick_cap is not None:
        if type(option_tick_cap) is not int or option_tick_cap <= 0:
            raise ValueError("Expected a positive physical option limit")
        design.update(version="plus-pair-v3-bounded-control", option_tick_cap=option_tick_cap,
                      reserve_suffix_ticks=8)
    return design


def freeze(world, stage, *, source_policy=None):
    if stage not in STAGES or (stage == "reset") != (len(world.history) == 0):
        raise ValueError("Invalid offline boundary stage")
    if not world.history and getattr(world, "reset_audit", {}).get("goal_after_settling"):
        raise ValueError("Cannot label an already-satisfied reset fork")
    spec = world.spec
    remaining = min(CFG["wall_budget_s"], world.deadline - time.monotonic())
    if remaining <= 0:
        raise ValueError("Cannot fork an expired boundary")
    context = {
        "source_policy": source_policy,
        "remaining_wall_s": remaining,
        "spec": asdict(spec),
        "identity": spec.identity,
        "stage": stage,
        "split": split_for(spec.suite, spec.original_task),
    }
    return native.freeze_boundary(world, "observed_native_prefix", context=context)


def persist(snapshot, path):
    native.write_boundary(snapshot, path)
    meta = json.loads((path / "fork.json").read_text())
    (path / "fork.sha256").write_text(fingerprint(meta))
    return fingerprint(meta)


def save(world, path, stage, *, source_policy=None):
    return persist(freeze(world, stage, source_policy=source_policy), path)


def inspect_fork(path, spec):
    meta = json.loads((path / "fork.json").read_text())
    if fingerprint(meta) != (path / "fork.sha256").read_text():
        raise ValueError("Fork manifest digest mismatch")
    ctx = meta["context"]
    if (
        ctx["spec"] != asdict(spec)
        or ctx["identity"] != spec.identity
        or meta["suite"] != spec.suite
        or meta["task_id"] != spec.task_index
        or meta["init"] != spec.init_index
        or meta["seed"] != spec.seed
        or meta["source"] != "observed_native_prefix"
        or ctx["split"] != split_for(spec.suite, spec.original_task)
    ):
        raise ValueError("Fork identity or split mismatch")
    return meta


@contextmanager
def preserved_rng():
    # Branches may share the host process with an unmodified parent world.
    py, np_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")
    cpu_rng = torch.get_rng_state() if torch else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(np_state)
        if torch:
            torch.set_rng_state(cpu_rng)


def _fork_proposal(world, policy, wall_budget, state_hash, couple):
    """Sample once on the strictly restored public boundary before executing either option."""
    obs = world.observation()
    before = len(policy.calls)
    started = time.monotonic()
    policy.deadline = started + wall_budget
    chunk = native_chunk(policy.act(obs, world.history[-24:]))
    wall = time.monotonic() - started
    (request,) = policy.calls[before:]
    if request["mode"] != "ACT" or not request["ok"]:
        raise ValueError("Expected one successful shared ACT request")
    chunk = couple(world, obs, chunk)
    x = temporal_features(
        world.spec.instruction,
        decision_history(world.boundary_observations),
        chunk,
        world.history,
        len(world.history),
    )
    return chunk, x, {"state_hash": state_hash, "actions": chunk.tolist(), "wall_s": wall, "request": request}


def paired(path, out, spec, policy, factory, make_harness, *, record_world=None, option_tick_cap=None):
    meta = inspect_fork(path, spec)
    source = meta["context"]["source_policy"]
    if source and any(source[k] != policy.identity[k] for k in source if not k.startswith("adapter")):
        raise ValueError("Fork-producing OFT and continuation base contracts differ")
    out.mkdir(parents=True, exist_ok=False)
    returns, arms = {}, {}
    start_hash = fingerprint(
        [
            spec.identity,
            meta["step"],
            meta["host_signatures"],
            meta["public_signatures"],
            meta["causal_history_sha256"],
            meta["model_xml_sha256"],
        ]
    )
    design = protocol(policy.identity, option_tick_cap=option_tick_cap)
    couple = CommonChunks()
    proposal = None
    wall_budget = meta["context"]["remaining_wall_s"]
    if not 0 < wall_budget <= design["wall_s"]:
        raise ValueError("Invalid captured wall budget")
    with preserved_rng():
        for mode, baseline in [("ACT", "B0"), ("AGENT", "B2")]:
            branch = out / mode
            branch.mkdir()

            def restore_world(saved):
                if saved != meta:
                    raise ValueError("Fork manifest changed between proposal and branch restore")
                return factory(spec, branch, saved)

            world = native.restore_public_start(path, world_factory=restore_world, audit_path=branch / "restore-proof.json")
            try:
                if world.spec.identity != spec.identity or world.tick_limit != spec.max_ticks:
                    raise ValueError("Restore changed the perturbation or horizon")
                if proposal is None:
                    chunk, x, proposal = _fork_proposal(world, policy, wall_budget, start_hash, couple)
                    execution_budget = max(0.0, wall_budget - proposal["wall_s"])
                recording = nullcontext() if record_world is None else record_world(world, branch)
                with recording, (branch / "events.jsonl").open("x") as trace:
                    suffix_keys = []

                    def record(row):
                        trace.write(json.dumps(row, allow_nan=False) + "\n")

                    result = run_episode(
                        world,
                        policy,
                        baseline,
                        lambda w: make_harness(w, branch),
                        wall_s=execution_budget,
                        first_act_chunk=chunk if mode == "ACT" else None,
                        option_tick_cap=option_tick_cap if mode == "AGENT" else None,
                        couple=couple,
                        log=record,
                        after_first_option=lambda w: suffix_keys.append(w.physics_key()),
                    )
                if result["reason"] in {"policy_error", "infrastructure_error"}:
                    raise ValueError("Incomplete fork arm: " + str(result["error"]))
                np.save(
                    branch / "executed_actions.npy", np.asarray(world.history[meta["step"] :]).reshape(-1, 7)
                )
                result["suffix_start_hash"] = suffix_keys[0] if suffix_keys else world.physics_key()
                result["suffix_ticks"] = result["ticks"] - result["first_option_ticks"]
                execution_wall = result["elapsed_s"]
                charged_wall = proposal["wall_s"] + execution_wall
                # Persist the forced option separately from deployment baseline IDs.
                del result["baseline"]
                result.update(
                    purpose="state_fork",
                    forced_mode=mode,
                    start=start_hash,
                    suffix="B0",
                    policy=policy.identity,
                    shared_proposal_id=proposal["request"]["id"],
                    shared_proposal_wall_s=proposal["wall_s"],
                    execution_budget_s=execution_budget,
                    execution_wall_s=execution_wall,
                    wall_budget_s=wall_budget,
                    elapsed_s=charged_wall,
                    wall_s=charged_wall,
                )
                returns[mode] = option_return(
                    result["success"], charged_wall, design["wall_s"], design["time_weight"]
                )
                arms[mode] = result
                (branch / "result.json").write_text(json.dumps(result, indent=2))
            finally:
                world.close()
    if arms["ACT"]["tick_budget"] != arms["AGENT"]["tick_budget"]:
        raise ValueError("Unequal fork tick budgets")
    pair = {
        "protocol": design,
        "state_hash": start_hash,
        "identity": spec.identity,
        "instance": spec.key,
        "task_spec": meta["context"]["spec"],
        "original": spec.original_task,
        "suite": spec.suite,
        "split": meta["context"]["split"],
        "stage": meta["context"]["stage"],
        "tick": meta["step"],
        "shared_proposal": proposal,
        "features": x.tolist(),
        "remaining_wall_s": meta["context"]["remaining_wall_s"],
        "returns": returns,
        "advantage": returns["AGENT"] - returns["ACT"],
        "arms": arms,
        "common_chunks_reused": couple.reused,
    }
    (out / "pair.json").write_text(json.dumps(pair, indent=2, allow_nan=False))
    return pair
