"""Harness v2.2 canonical handoff reset: ONLY table_repaired (abolishes 0/14 in_hand_lifted trap)."""

from __future__ import annotations

from typing import Any

import numpy as np

from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements

VALID_HANDOFF_MODES_V22 = ("table_repaired",)
SHORT_BUDGET_SKIP_RESET_CONTROLS_V22 = 80


def arm_is_holding_in_midair(env: Any) -> str | None:
    """Return arm name if an arm appears to hold an object lifted off the table (blocks unsafe handoff)."""
    meas = robot_measurements(env.robot)
    for idx, arm in enumerate(("left", "right")):
        ap = float(meas["actual_gripper_normalized"][idx])
        cmd = float(meas["commanded_joint_vector"][6 if arm == "left" else 13])
        ee_z = float(env.get_arm_pose(arm)[2])
        if cmd < 0.25 and 0.035 <= ap <= 0.85 and ee_z > 0.84:
            return arm
    return None


def _smooth_joint_reset_arm_v22(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    target_q6: np.ndarray,
    target_gripper: float,
    *,
    max_step_rad: float = 0.22,
) -> int:
    """Budget-safe smooth joint-space interpolation back to home_qpos when IK planning fails."""
    from rua_dualmode.harness.v2_2.executor import _budget_remaining

    before = len(executor.actions)
    meas = robot_measurements(env.robot)
    q_cur = meas["actual_joint_vector"].astype(float).copy()
    sl = slice(0, 6) if arm == "left" else slice(7, 13)
    g_idx = 6 if arm == "left" else 13
    q_start = q_cur[sl].copy()
    max_diff = float(np.max(np.abs(target_q6 - q_start)))
    n_steps = max(2, min(18, int(np.ceil(max_diff / max_step_rad))))
    for i in range(1, n_steps + 1):
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        alpha = i / n_steps
        cmd = executor.held_robot_target()
        cmd[sl] = (1.0 - alpha) * q_start + alpha * target_q6
        cmd[g_idx] = float(target_gripper)
        executor.control(cmd)
    return len(executor.actions) - before


def _return_arm_home_v22(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    *,
    init_qpos: np.ndarray | None = None,
    open_gripper: bool = True,
) -> dict[str, Any]:
    """Safely open, lift, and return one arm to step=0 canonical home manifold using fast v2.2 IK + budget guards."""
    from rua_dualmode.harness.v2_2.executor import _budget_remaining, _safe_gripper_primitive_v22, execute_move_with_ik_fallback_v22

    controls_before = len(executor.actions)
    if open_gripper and not env.eval_success and _budget_remaining(executor) > 0:
        ap = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
        if ap < 0.80:
            _safe_gripper_primitive_v22(env, executor, arm, "open")

    lifted = False
    if not env.eval_success and _budget_remaining(executor) > 0:
        pose = np.asarray(env.get_arm_pose(arm), dtype=float)
        if pose[2] < 0.90:
            target_xyz = pose[:3].copy()
            target_xyz[2] = min(1.06, max(pose[2] + 0.075, 0.90))
            try:
                execute_move_with_ik_fallback_v22(
                    env, executor, arm, target_xyz, pose[3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
                )
                lifted = True
            except (PlanningFailure, AssertionError):
                lifted = False

    orig_pose = np.asarray(
        env.robot.left_original_pose if arm == "left" else env.robot.right_original_pose,
        dtype=float,
    )
    sl = slice(0, 6) if arm == "left" else slice(7, 13)
    if init_qpos is not None:
        home_q6 = np.asarray(init_qpos, dtype=float).reshape(14)[sl]
    else:
        home_q6 = np.asarray(
            env.robot.left_homestate if arm == "left" else env.robot.right_homestate,
            dtype=float,
        )

    method = "budget_exhausted"
    if not env.eval_success and _budget_remaining(executor) > 0:
        method = "ik_original_pose"
        try:
            execute_move_with_ik_fallback_v22(env, executor, arm, orig_pose[:3], orig_pose[3:])
            cur_q6 = robot_measurements(env.robot)["actual_joint_vector"][sl]
            if not env.eval_success and _budget_remaining(executor) > 0 and float(np.max(np.abs(cur_q6 - home_q6))) > 0.08:
                _smooth_joint_reset_arm_v22(env, executor, arm, home_q6, 1.0 if open_gripper else 0.0)
                method = "ik_plus_joint_align"
        except (PlanningFailure, AssertionError):
            if not env.eval_success and _budget_remaining(executor) > 0:
                _smooth_joint_reset_arm_v22(env, executor, arm, home_q6, 1.0 if open_gripper else 0.0)
                method = "joint_interpolation_fallback"

    cur_q6 = robot_measurements(env.robot)["actual_joint_vector"][sl]
    q_err = float(np.max(np.abs(cur_q6 - home_q6)))
    return {
        "arm": arm,
        "lifted_before_return": lifted,
        "method": method,
        "max_home_joint_err_rad": round(q_err, 4),
        "native_controls": len(executor.actions) - controls_before,
    }


def canonical_handoff_reset_v22(
    env: Any,
    executor: NativeExecutor,
    mode: str = "table_repaired",
    *,
    init_qpos: np.ndarray | None = None,
) -> dict[str, Any]:
    """Reset both arms cleanly to step=0 home_qpos (strictly table_repaired only, budget-safe)."""
    from rua_dualmode.harness.v2_2.executor import _budget_remaining

    if mode not in VALID_HANDOFF_MODES_V22:
        raise ValueError(
            f"Harness v2.2 only permits handoff mode {VALID_HANDOFF_MODES_V22}; got {mode!r}. "
            "Mid-air handoff ('in_hand_lifted') is abolished; complete placement via place_3d() instead."
        )

    controls_before = len(executor.actions)
    details: dict[str, Any] = {"mode": mode, "completed_during_reset": False}
    try:
        l_z = float(env.get_arm_pose("left")[2])
        r_z = float(env.get_arm_pose("right")[2])
        order = ("left", "right") if l_z <= r_z else ("right", "left")
        arm_logs = {}
        for arm in order:
            if env.eval_success or _budget_remaining(executor) <= 0:
                break
            arm_logs[arm] = _return_arm_home_v22(env, executor, arm, init_qpos=init_qpos, open_gripper=True)
        details["arms"] = arm_logs
    except TaskCompleted:
        details["completed_during_reset"] = True
    except (PlanningFailure, AssertionError) as exc:
        details["reset_warning"] = str(exc)[:200]

    details["completed_during_reset"] = bool(details["completed_during_reset"] or env.eval_success)
    details["native_controls"] = len(executor.actions) - controls_before
    details["final_native_step"] = int(env.take_action_cnt)
    return details


def handoff_or_direct_requery_v22(
    env: Any,
    executor: NativeExecutor,
    *,
    init_qpos: np.ndarray | None = None,
    min_controls_for_home_reset: int = SHORT_BUDGET_SKIP_RESET_CONTROLS_V22,
) -> dict[str, Any]:
    """Runtime short-budget handoff guard shared by Stage C3 Gate 2 & Phase D student executors.

    When remaining native controls < min_controls_for_home_reset (default 80: ~35-step dual-arm home reset
    + 1 full 50-step StarVLA ACT chunk), skip the costly home reset (0 native controls spent) and hand off
    via immediate cache-cleared direct_requery so ACT never starves at act_controls == 0.
    """
    rem_controls = int(env.step_lim) - int(env.take_action_cnt)
    threshold = int(min_controls_for_home_reset)
    if rem_controls < threshold:
        return {
            "mode": "direct_requery_short_budget",
            "skipped_reset": True,
            "remaining_controls_at_handoff": rem_controls,
            "min_controls_for_home_reset": threshold,
            "reason": f"remaining_controls={rem_controls} < {threshold}",
            "completed_during_reset": bool(env.eval_success),
            "native_controls": 0,
            "final_native_step": int(env.take_action_cnt),
        }
    rep = canonical_handoff_reset_v22(env, executor, mode="table_repaired", init_qpos=init_qpos)
    rep["skipped_reset"] = False
    rep["remaining_controls_at_handoff"] = rem_controls
    rep["min_controls_for_home_reset"] = threshold
    return rep
