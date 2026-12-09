"""Fermata harness Handoff & Lossless Zero-Drift direct_keep Continuation.

Fixes the out-of-phase S1 re-query bug on direct_keep by preserving and resuming the exact
causal in-flight System 1 action chunk `(initial_chunk, initial_cursor)` with 0 physical steps
of perturbation, while enforcing Hook 3 non-holding idle-arm gripper hygiene on repaired handoffs.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from fermata.harness.robotwin.monitor import GenericKinematicMonitorExt
from fermata.harness.robotwin.tool_bank import (
    arm_is_holding_in_midair as arm_is_holding_in_midair,
    clean_idle_arms_hygiene,
    dynamic_safety_floors,
    execute_move,
    occupied_arms_live,
)
from fermata.harness.executor import TCP_OFFSET_M, _rot_to_quat_wxyz, canonical_approach_rotation
from fermata.harness.ext.executor import _budget_remaining, _safe_gripper_primitive_ext
from fermata.harness.ext.handoff import (
    SHORT_BUDGET_SKIP_RESET_CONTROLS_EXT as SHORT_BUDGET_SKIP_RESET_CONTROLS,
    _return_arm_home_ext,
    handoff_or_direct_requery_ext,
)
from fermata.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from fermata.sim.robotwin.return_reentry import camera_rgb

VALID_HANDOFF_MODES = ("direct_keep", "table_repaired", "pregrasp_stage", "keep_grasp_direct")


def handoff(
    env: Any,
    executor: NativeExecutor,
    handoff_spec: dict[str, Any] | None,
    *,
    init_qpos: np.ndarray | None = None,
    est_table_z_m: float | None = None,
    min_controls_for_home_reset: int = SHORT_BUDGET_SKIP_RESET_CONTROLS,
) -> dict[str, Any]:
    """Execute lossless direct_keep OR non-destructive Hook-3 idle hygiene + canonical handoff."""
    spec = handoff_spec or {"mode": "table_repaired"}
    mode = str(spec.get("mode") or "table_repaired")
    if mode not in VALID_HANDOFF_MODES:
        mode = "table_repaired"

    # Zero-perturbation fast exit: 0 physical controls, 0 idle motion, exact S1 phase continuation!
    if mode == "direct_keep":
        return {
            "mode": "direct_keep",
            "idle_hygiene": {"native_controls": 0, "actions": []},
            "completed_during_reset": bool(env.eval_success),
            "skipped_reset": True,
            "native_controls": 0,
        }

    occ_live = occupied_arms_live(env)
    held_mid = arm_is_holding_in_midair(env)
    if mode == "keep_grasp_direct" or held_mid is not None or any(occ_live.values()):
        cleanup = clean_idle_arms_hygiene(env, executor, init_qpos=init_qpos, retract_encroaching=False)
        return {
            "mode": "keep_grasp_direct",
            "occupied_arms": occ_live,
            "held_midair": held_mid,
            "idle_hygiene": cleanup,
            "completed_during_reset": bool(cleanup["completed_during_cleanup"] or env.eval_success),
            "skipped_reset": True,
            "native_controls": int(cleanup["native_controls"]),
        }

    cleanup = clean_idle_arms_hygiene(env, executor, init_qpos=init_qpos, retract_encroaching=False)
    if cleanup["completed_during_cleanup"] or bool(env.eval_success):
        return {
            "mode": mode,
            "idle_hygiene": cleanup,
            "completed_during_reset": True,
            "skipped_reset": False,
            "native_controls": cleanup["native_controls"],
        }

    _, min_ee_z = dynamic_safety_floors(est_table_z_m)
    rem_controls = int(env.step_lim) - int(env.take_action_cnt)
    if mode == "pregrasp_stage" and rem_controls >= int(min_controls_for_home_reset) and spec.get("xyz_mm") is not None:
        controls_before = len(executor.actions)
        arm = str(spec.get("arm") or ("left" if float(spec["xyz_mm"][0]) < 0.0 else "right"))
        other = "right" if arm == "left" else "left"
        approach = str(spec.get("approach") or "top")
        staged = False
        try:
            _return_arm_home_ext(env, executor, other, init_qpos=init_qpos, open_gripper=True)
            if not env.eval_success and _budget_remaining(executor) >= 30:
                _safe_gripper_primitive_ext(env, executor, arm, "open")
                rot = canonical_approach_rotation(env, arm, approach=approach)
                app_dir = rot.as_matrix()[:, 0]
                tcp_m = np.asarray(spec["xyz_mm"], dtype=float) / 1000.0
                tcp_m[2] = max(tcp_m[2] + 0.10, min_ee_z + 0.08)
                ee_m = tcp_m - TCP_OFFSET_M * app_dir
                ee_m[2] = max(ee_m[2], min_ee_z + 0.08)
                execute_move(env, executor, arm, ee_m, _rot_to_quat_wxyz(rot), approach_dir_world=app_dir)
                staged = True
        except TaskCompleted:
            return {
                "mode": "pregrasp_stage",
                "idle_hygiene": cleanup,
                "staged": True,
                "completed_during_reset": True,
                "skipped_reset": False,
                "native_controls": cleanup["native_controls"] + (len(executor.actions) - controls_before),
            }
        except (PlanningFailure, AssertionError):
            staged = False

        if staged:
            return {
                "mode": "pregrasp_stage",
                "arm": arm,
                "idle_hygiene": cleanup,
                "staged": True,
                "completed_during_reset": bool(env.eval_success),
                "skipped_reset": False,
                "native_controls": cleanup["native_controls"] + (len(executor.actions) - controls_before),
            }

    rep = handoff_or_direct_requery_ext(
        env, executor, init_qpos=init_qpos, min_controls_for_home_reset=min_controls_for_home_reset
    )
    rep["idle_hygiene"] = cleanup
    return rep


async def run_reentrant_s1_burst(
    bench: Any,
    conn: Any,
    instruction: str,
    writer: Any,
    modes_ds: Any,
    *,
    burst_steps: int = 125,
    allow_reentry: bool = True,
    min_remaining_for_reentry: int = 75,
    min_burst_progress_mm: float = 15.0,
    initial_chunk: np.ndarray | None = None,
    initial_cursor: int = 50,
    direct_keep_resume: bool = False,
) -> dict[str, Any]:
    """Run frozen System 1 ACT with ext monitor watching, OR exact phase-matched direct_keep resume."""
    env = bench._env
    step_lim = int(env.step_lim)
    monitor = GenericKinematicMonitorExt(step_limit=step_lim, earliest_step=40)
    prev_render_every = bench.render_every
    bench.render_every = 10**9

    # Exact in-flight chunk continuation when direct_keep_resume=True (0-drift bit-exact S1 continuation!)
    chunk: np.ndarray | None = None if initial_chunk is None else np.asarray(initial_chunk, dtype=np.float64).copy()
    cursor = int(initial_cursor) if chunk is not None else 50
    effective_allow_reentry = False if direct_keep_resume else bool(allow_reentry)

    steps_run = 0
    query_hashes: list[str] = []
    start_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float32)
    start_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float32)
    win_start_l = start_l.copy()
    win_start_r = start_r.copy()
    reenter_s2 = False
    reenter_reason: str | None = None
    obs = env.get_obs()

    try:
        while int(env.take_action_cnt) < step_lim and not bool(env.eval_success):
            need_query = chunk is None or cursor >= len(chunk)
            if need_query and obs is None:
                obs = env.get_obs()
            if obs is not None:
                q = np.asarray(obs["joint_action"]["vector"], dtype=np.float32).copy()
            else:
                q = np.asarray(
                    env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState(),
                    dtype=np.float32,
                )

            public: dict[str, np.ndarray] | None = None
            new_chunk = None
            if need_query:
                public = camera_rgb(obs)
                res = await conn.act({"images": public, "task_description": instruction})
                chunk = np.asarray(res["actions"], dtype=np.float64).copy()
                assert chunk.shape == (50, 14) and np.isfinite(chunk).all()
                cursor = 0
                new_chunk = chunk
                query_hashes.append(hashlib.sha256(np.ascontiguousarray(chunk, dtype=np.float32).tobytes()).hexdigest())

            l_ee = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float32)
            r_ee = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float32)
            mon = monitor.update(q, l_ee, r_ee, new_chunk=new_chunk, global_step=int(env.take_action_cnt))

            control = chunk[cursor].copy()
            r = bench.step({"actions": control})
            writer.append(public, q, control, cursor)
            modes_ds.resize(writer.n, axis=0)
            modes_ds[writer.n - 1] = b"act"
            cursor += 1
            steps_run += 1
            obs = r.obs

            if r.done or bool(env.eval_success):
                break

            rem = step_lim - int(env.take_action_cnt)
            if effective_allow_reentry and rem >= int(min_remaining_for_reentry):
                if mon["triggered"] and steps_run >= 40:
                    reenter_s2 = True
                    reenter_reason = f"monitor_ext:{mon['reason']} at step {int(env.take_action_cnt)}"
                    break
                if steps_run > 0 and (steps_run % int(burst_steps) == 0):
                    cur_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float32)
                    cur_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float32)
                    net_mm = max(
                        float(np.linalg.norm(cur_l - win_start_l) * 1000.0),
                        float(np.linalg.norm(cur_r - win_start_r) * 1000.0),
                    )
                    if net_mm < float(min_burst_progress_mm):
                        reenter_s2 = True
                        reenter_reason = (
                            f"burst_no_net_progress({net_mm:.1f}mm<{min_burst_progress_mm:.0f}mm) "
                            f"after {steps_run} ACT controls at step {int(env.take_action_cnt)}"
                        )
                        break
                    win_start_l = cur_l.copy()
                    win_start_r = cur_r.copy()
    finally:
        bench.render_every = prev_render_every

    return {
        "official_success": bool(env.eval_success),
        "act_controls": int(steps_run),
        "query_hashes": query_hashes,
        "reenter_s2": bool(reenter_s2),
        "reenter_reason": reenter_reason,
        "direct_keep_resumed": bool(direct_keep_resume),
    }


__all__ = [
    "SHORT_BUDGET_SKIP_RESET_CONTROLS",
    "VALID_HANDOFF_MODES",
    "handoff",
    "run_reentrant_s1_burst",
]
