"""Experiment 2: single-model dual-mode end-to-end closed-loop evaluation.

One backbone, one process:

1. ACT mode (Code LoRA disabled) emits action chunks.
2. The public kinematic monitor watches proprioception only.
3. When it fires, the State Forking Router (optional) decides whether to switch.
4. Agent mode (Code LoRA enabled) writes harness programs (``ground`` / ``grasp_3d`` /
   ``place_3d`` / ``nudge_3d`` ...) executed by the zero-privilege harness.
5. ``canonical_handoff_reset`` returns the robot to the visual manifold and ACT resumes.

Baselines run in the same entry point via ``--mode act_only``.
"""

from __future__ import annotations

import time
from typing import Any

from benchmarks.common.adapter import SimEnvAdapter
from benchmarks.common.policy import DualModePolicy, KinematicFailureMonitor, LinearStateForkingRouter


def run_episode(env: SimEnvAdapter, policy: DualModePolicy, task: str, init_state: int, *, seed: int,
                mode: str, router: LinearStateForkingRouter | None, max_switches: int,
                agent_budget: int, agent_rounds: int, reset_mode: str,
                monitor_kwargs: dict[str, Any]) -> dict[str, Any]:
    horizon = env.max_steps(task)
    obs = env.reset(task, init_state, seed)
    monitor_kwargs = {"embodiment": env.embodiment, **monitor_kwargs}
    monitor = KinematicFailureMonitor(step_limit=horizon, **monitor_kwargs)
    events: list[dict[str, Any]] = []
    switches = 0
    t0 = time.time()
    while obs.step < horizon and not env.success():
        chunk = policy.act(obs)
        obs = env.step_action_chunk(chunk)
        info = monitor.update(obs, chunk)
        if mode == "act_only" or not info["triggered"] or switches >= max_switches:
            continue
        features = monitor.features()
        if router is not None and not router.choose_agent(features):
            events.append({"step": obs.step, "reason": info["reason"], "routed": "act"})
            continue
        switches += 1
        signal = {"reason": info["reason"], "features": {k: float(v) for k, v in info["features"].items()}}
        used, rounds = 0, []
        for _ in range(agent_rounds):
            if env.success() or used >= agent_budget:
                break
            decision = policy.agent(env.public_observation(), signal)
            receipt = env.execute_agent_decision(decision, agent_budget - used)
            used += int(receipt.get("controls", 0))
            rounds.append({"decision": decision, "receipt": receipt})
            if receipt.get("return_act"):
                break
        reset = None if env.success() else env.canonical_reset(reset_mode)
        events.append({"step": obs.step, "reason": info["reason"], "routed": "agent",
                       "agent_controls": used, "rounds": rounds, "reset": reset})
        obs = env.public_observation()
        monitor = KinematicFailureMonitor(step_limit=horizon, **monitor_kwargs)
    return {"task": task, "init_state": init_state, "seed": seed, "mode": mode,
            "success": bool(env.success()), "steps": obs.step, "switches": switches,
            "events": events, "seconds": time.time() - t0}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"episodes": len(rows)}
    if rows:
        out["success_rate"] = sum(r["success"] for r in rows) / len(rows)
        out["mean_switches"] = sum(r["switches"] for r in rows) / len(rows)
        tasks = sorted({r["task"] for r in rows})
        out["per_task"] = {t: sum(r["success"] for r in rows if r["task"] == t) / max(1, sum(r["task"] == t for r in rows))
                           for t in tasks}
    return out
