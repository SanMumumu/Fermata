"""Mechanism 4: Closed-Loop step_vla(steps=80) Sub-Tool inside System 2 (Fermata harness).

Allows System 2 to invoke the frozen System 1 visuomotor policy (Official 140K, disable_adapter())
for a bounded number of native controls (25..150, default 80) to execute compliant mm-scale contact
interactions after 3D primitives align/clear the workspace, then inspect fresh RGB + proprioception
and continue or finish. All steps flow through NativeExecutor for exact step accounting.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable

import numpy as np

from fermata.harness.robotwin.tool_bank import clean_idle_arms_hygiene
from fermata.harness.ext.executor import _budget_remaining
from fermata.sim.robotwin.native_executor import NativeExecutor, TaskCompleted
from fermata.sim.robotwin.public_observation import robot_measurements
from fermata.sim.robotwin.return_reentry import camera_rgb


def execute_step_vla(
    env: Any,
    executor: NativeExecutor,
    vla_act_fn: Callable[[dict[str, np.ndarray], str], np.ndarray],
    instruction: str,
    *,
    steps: int = 80,
    init_qpos: np.ndarray | None = None,
    clean_idle_before: bool = True,
) -> dict[str, Any]:
    """Run frozen System 1 ACT closed-loop for `steps` controls inside System 2 without exiting System 2."""
    n_req = int(np.clip(int(steps), 25, 150))
    controls_before = len(executor.actions)
    before_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float64) * 1000.0
    before_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float64) * 1000.0
    meas0 = robot_measurements(env.robot)
    ap_l0 = float(meas0["actual_gripper_normalized"][0])
    ap_r0 = float(meas0["actual_gripper_normalized"][1])

    hygiene_controls = 0
    if clean_idle_before and not env.eval_success and _budget_remaining(executor) >= 25:
        hyg = clean_idle_arms_hygiene(env, executor, init_qpos=init_qpos, retract_encroaching=False)
        hygiene_controls = int(hyg.get("native_controls", 0))
        if hyg.get("completed_during_cleanup") or env.eval_success:
            raise TaskCompleted("Task completed during pre-step_vla idle hygiene")

    rem = _budget_remaining(executor)
    n_run = min(n_req, max(0, rem))
    chunk: np.ndarray | None = None
    cursor = 50
    vla_steps = 0
    query_hashes: list[str] = []

    for _ in range(n_run):
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        if chunk is None or cursor >= len(chunk):
            obs = env.get_obs()
            public_imgs = camera_rgb(obs)
            chunk = np.asarray(vla_act_fn(public_imgs, instruction), dtype=np.float64).copy()
            if chunk.ndim != 2 or chunk.shape[1] != 14 or not np.isfinite(chunk).all():
                raise RuntimeError(f"step_vla received invalid chunk shape {chunk.shape}")
            cursor = 0
            query_hashes.append(hashlib.sha256(np.ascontiguousarray(chunk, dtype=np.float32).tobytes()).hexdigest()[:12])

        action = chunk[cursor].copy()
        cursor += 1
        executor.control(action)
        vla_steps += 1
        if env.eval_success:
            raise TaskCompleted("Task completed during step_vla closed-loop execution")

    after_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float64) * 1000.0
    after_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float64) * 1000.0
    meas1 = robot_measurements(env.robot)
    ap_l1 = float(meas1["actual_gripper_normalized"][0])
    ap_r1 = float(meas1["actual_gripper_normalized"][1])
    l_disp = float(np.linalg.norm(after_l - before_l))
    r_disp = float(np.linalg.norm(after_r - before_r))

    return {
        "status": "ok",
        "vla_steps_executed": int(vla_steps),
        "hygiene_controls": int(hygiene_controls),
        "native_controls": len(executor.actions) - controls_before,
        "ee_disp_mm": round(max(l_disp, r_disp), 1),
        "left_ee_disp_mm": round(l_disp, 1),
        "right_ee_disp_mm": round(r_disp, 1),
        "left_aperture_delta": round(ap_l1 - ap_l0, 3),
        "right_aperture_delta": round(ap_r1 - ap_r0, 3),
        "query_hashes": query_hashes,
    }


__all__ = [
    "execute_step_vla",
]
