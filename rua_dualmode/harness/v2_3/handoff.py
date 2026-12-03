"""Harness v2.3 Handoff & BAPL Idle-Arm Guard:
- bapl_clean_idle_arms_v23: opens idle half-closed grippers (<0.90) & clears encroaching idle arms before handoff/finish
- Supports 'table_repaired' (home reset / <80 skip-reset) and 'pregrasp_stage' (empty working arm aligned 10cm above target)
- run_reentrant_s1_burst_v23: bounded S1 ACT burst (100-150 steps) with online Monitor v2.1 re-entry back to System 2.
"""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from rua_dualmode.harness.executor import MIN_SAFE_EE_Z_M, TCP_OFFSET_M, _rot_to_quat_wxyz, canonical_approach_rotation
from rua_dualmode.monitor.kinematic import GenericKinematicMonitorV21
from rua_dualmode.harness.v2_2.handoff import SHORT_BUDGET_SKIP_RESET_CONTROLS_V22 as SHORT_BUDGET_SKIP_RESET_CONTROLS_V23, _return_arm_home_v22, arm_is_holding_in_midair, handoff_or_direct_requery_v22
from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements
from rua_dualmode.sim.robotwin.return_reentry import camera_rgb

VALID_HANDOFF_MODES_V23 = ("direct_keep", "table_repaired", "pregrasp_stage", "keep_grasp_direct")
OCCUPIED_APERTURE_MIN = 0.06
OCCUPIED_APERTURE_MAX = 0.88


def _occupied_arms_live(env: Any) -> dict[str, bool]:
    meas = robot_measurements(env.robot)
    aps = meas["actual_gripper_normalized"]
    return {
        "left": bool(OCCUPIED_APERTURE_MIN < float(aps[0]) < OCCUPIED_APERTURE_MAX),
        "right": bool(OCCUPIED_APERTURE_MIN < float(aps[1]) < OCCUPIED_APERTURE_MAX),
    }


def bapl_clean_idle_arms_v23(
    env: Any,
    executor: NativeExecutor,
    *,
    init_qpos: np.ndarray | None = None,
    retract_encroaching: bool = True,
) -> dict[str, Any]:
    """BAPL Idle-Arm Guard: open any non-holding idle gripper < 0.90 (+8 settle steps) and clear workspace encroachment.
    Strictly preserves any occupied/holding arm (0.06 < aperture < 0.88 or mid-air held) to prevent dropping objects!
    """
    from rua_dualmode.harness.v2_2.executor import _budget_remaining, _safe_gripper_primitive_v22

    before_c = len(executor.actions)
    held_arm = arm_is_holding_in_midair(env)
    occ_live = _occupied_arms_live(env)
    cleaned: dict[str, Any] = {"held_arm": held_arm, "occupied_arms": occ_live, "actions": []}

    try:
        for idx, arm in enumerate(("left", "right")):
            if env.eval_success or _budget_remaining(executor) < 12:
                break
            if arm == held_arm or occ_live.get(arm, False):
                continue
            meas = robot_measurements(env.robot)
            ap = float(meas["actual_gripper_normalized"][idx])
            cmd_g = float(meas["commanded_joint_vector"][6 if arm == "left" else 13])
            if ap < 0.90 or cmd_g < 0.90:
                _safe_gripper_primitive_v22(env, executor, arm, "open")
                # 8 settle steps holding open so contact/success checks register cleanly
                cmd = executor.held_robot_target()
                cmd[6 if arm == "left" else 13] = 1.0
                for _ in range(min(8, _budget_remaining(executor))):
                    if env.eval_success:
                        break
                    executor.control(cmd)
                cleaned["actions"].append(f"opened_idle_{arm}_from_{ap:.2f}")

            if retract_encroaching and not env.eval_success and _budget_remaining(executor) >= 95:
                pose = np.asarray(env.get_arm_pose(arm), dtype=float)
                if abs(pose[0]) < 0.22 and pose[1] > -0.18 and pose[2] < 0.92:
                    _return_arm_home_v22(env, executor, arm, init_qpos=init_qpos, open_gripper=True)
                    cleaned["actions"].append(f"retracted_encroaching_{arm}")
    except TaskCompleted:
        cleaned["completed_during_cleanup"] = True
    except (PlanningFailure, AssertionError) as exc:
        cleaned["cleanup_warning"] = str(exc)[:180]

    cleaned["completed_during_cleanup"] = bool(cleaned.get("completed_during_cleanup") or env.eval_success)
    cleaned["native_controls"] = len(executor.actions) - before_c
    return cleaned


def handoff_v23(
    env: Any,
    executor: NativeExecutor,
    handoff_spec: dict[str, Any] | None,
    *,
    init_qpos: np.ndarray | None = None,
    min_controls_for_home_reset: int = SHORT_BUDGET_SKIP_RESET_CONTROLS_V23,
) -> dict[str, Any]:
    """Execute non-destructive BAPL cleanup + canonical handoff ('keep_grasp_direct'|'table_repaired'|'pregrasp_stage')."""
    from rua_dualmode.harness.v2_2.executor import _budget_remaining, _safe_gripper_primitive_v22, execute_move_with_ik_fallback_v22

    spec = handoff_spec or {"mode": "table_repaired"}
    mode = str(spec.get("mode") or "table_repaired")
    if mode not in VALID_HANDOFF_MODES_V23:
        mode = "table_repaired"

    # Zero-perturbation fast exit for normal false-alarm entries: 0 controls, no BAPL open, no arm motion!
    if mode == "direct_keep":
        return {
            "mode": "direct_keep",
            "bapl_cleanup": {"native_controls": 0, "actions": []},
            "completed_during_reset": bool(env.eval_success),
            "skipped_reset": True,
            "native_controls": 0,
        }

    # Non-destructive Occupied-Arm Handoff Guard: if either arm holds an object (0.06 < ap < 0.88),
    # NEVER open its gripper or reset it to home_qpos — preserve its pose & grip intact and hand directly to S1!
    occ_live = _occupied_arms_live(env)
    held_mid = arm_is_holding_in_midair(env)
    if mode == "keep_grasp_direct" or held_mid is not None or any(occ_live.values()):
        cleanup = bapl_clean_idle_arms_v23(env, executor, init_qpos=init_qpos, retract_encroaching=False)
        return {
            "mode": "keep_grasp_direct",
            "occupied_arms": occ_live,
            "held_midair": held_mid,
            "bapl_cleanup": cleanup,
            "completed_during_reset": bool(cleanup["completed_during_cleanup"] or env.eval_success),
            "skipped_reset": True,
            "native_controls": int(cleanup["native_controls"]),
        }

    cleanup = bapl_clean_idle_arms_v23(env, executor, init_qpos=init_qpos, retract_encroaching=False)
    if cleanup["completed_during_cleanup"] or bool(env.eval_success):
        return {
            "mode": mode,
            "bapl_cleanup": cleanup,
            "completed_during_reset": True,
            "skipped_reset": False,
            "native_controls": cleanup["native_controls"],
        }

    rem_controls = int(env.step_lim) - int(env.take_action_cnt)
    if mode == "pregrasp_stage" and rem_controls >= int(min_controls_for_home_reset) and spec.get("xyz_mm") is not None:
        controls_before = len(executor.actions)
        arm = str(spec.get("arm") or ("left" if float(spec["xyz_mm"][0]) < 0.0 else "right"))
        other = "right" if arm == "left" else "left"
        approach = str(spec.get("approach") or "top")
        staged = False
        try:
            _return_arm_home_v22(env, executor, other, init_qpos=init_qpos, open_gripper=True)
            if not env.eval_success and _budget_remaining(executor) >= 30:
                _safe_gripper_primitive_v22(env, executor, arm, "open")
                rot = canonical_approach_rotation(env, arm, approach=approach)
                app_dir = rot.as_matrix()[:, 0]
                tcp_m = np.asarray(spec["xyz_mm"], dtype=float) / 1000.0
                tcp_m[2] = max(tcp_m[2] + 0.10, 0.85)
                ee_m = tcp_m - TCP_OFFSET_M * app_dir
                ee_m[2] = max(ee_m[2], MIN_SAFE_EE_Z_M + 0.08)
                execute_move_with_ik_fallback_v22(
                    env, executor, arm, ee_m, _rot_to_quat_wxyz(rot), approach_dir_world=app_dir
                )
                staged = True
        except TaskCompleted:
            return {
                "mode": "pregrasp_stage",
                "bapl_cleanup": cleanup,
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
                "bapl_cleanup": cleanup,
                "staged": True,
                "completed_during_reset": bool(env.eval_success),
                "skipped_reset": False,
                "native_controls": cleanup["native_controls"] + (len(executor.actions) - controls_before),
            }

    # Default / fallback: canonical table_repaired with <80 short-budget skip-reset guard
    rep = handoff_or_direct_requery_v22(
        env, executor, init_qpos=init_qpos, min_controls_for_home_reset=min_controls_for_home_reset
    )
    rep["bapl_cleanup"] = cleanup
    return rep


async def run_reentrant_s1_burst_v23(
    bench: Any,
    conn: Any,
    instruction: str,
    writer: Any,
    modes_ds: Any,
    *,
    burst_steps: int = 125,
    allow_reentry: bool = True,
    min_remaining_for_reentry: int = 90,
    min_burst_progress_mm: float = 15.0,
) -> dict[str, Any]:
    """Run frozen System 1 ACT with online Monitor v2.1 watching for re-entry back into System 2.

    If allow_reentry=True:
      - Monitors the first `burst_steps` (default 125 = 2.5 H50 chunks). If Monitor v2.1 triggers
        or the burst finishes with max EE net displacement < min_burst_progress_mm and remaining controls
        >= min_remaining_for_reentry, returns `reenter_s2=True` with an explicit stall reason!
      - If S1 makes smooth active progress past `burst_steps`, continues streaming S1 ACT while Monitor v2.1
        still watches; if a later stall occurs with >= min_remaining_for_reentry controls, returns `reenter_s2=True`.
    """
    env = bench._env
    step_lim = int(env.step_lim)
    monitor = GenericKinematicMonitorV21(step_limit=step_lim, earliest_step=40)
    prev_render_every = bench.render_every
    bench.render_every = 10**9

    chunk: np.ndarray | None = None
    cursor = 50
    steps_run = 0
    query_hashes: list[str] = []
    start_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float32)
    start_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float32)
    reenter_s2 = False
    reenter_reason: str | None = None
    obs = env.get_obs()

    try:
        while int(env.take_action_cnt) < step_lim and not bool(env.eval_success):
            need_query = chunk is None or cursor >= 50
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
            mon = monitor.update(q, l_ee, r_ee, new_chunk=new_chunk)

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
            if allow_reentry and rem >= int(min_remaining_for_reentry):
                if mon["triggered"] and steps_run >= 40:
                    reenter_s2 = True
                    reenter_reason = f"monitor_v2_1:{mon['reason']} at step {int(env.take_action_cnt)}"
                    break
                if steps_run == int(burst_steps):
                    cur_l = np.asarray(env.get_arm_pose("left")[:3], dtype=np.float32)
                    cur_r = np.asarray(env.get_arm_pose("right")[:3], dtype=np.float32)
                    net_mm = max(
                        float(np.linalg.norm(cur_l - start_l) * 1000.0),
                        float(np.linalg.norm(cur_r - start_r) * 1000.0),
                    )
                    if net_mm < float(min_burst_progress_mm):
                        reenter_s2 = True
                        reenter_reason = (
                            f"burst_no_net_progress({net_mm:.1f}mm<{min_burst_progress_mm:.0f}mm) "
                            f"after {steps_run} ACT controls at step {int(env.take_action_cnt)}"
                        )
                        break
    finally:
        bench.render_every = prev_render_every

    return {
        "official_success": bool(env.eval_success),
        "act_controls": int(steps_run),
        "query_hashes": query_hashes,
        "reenter_s2": bool(reenter_s2),
        "reenter_reason": reenter_reason,
    }
