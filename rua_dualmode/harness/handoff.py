"""Canonical visual-manifold handoff resets for vision-only StarVLA ACT re-entry.

Strictly public-observation compliant: uses ONLY robot home poses, init_qpos, and NativeExecutor.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from rua_dualmode.harness.executor import MIN_SAFE_EE_Z_M, TCP_OFFSET_M, canonical_approach_rotation, execute_move_with_ik_fallback, _rot_to_quat_wxyz
from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements

VALID_HANDOFF_MODES = ("table_repaired", "pregrasp_aligned", "in_hand_lifted")


def _smooth_joint_reset_arm(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    target_q6: np.ndarray,
    target_gripper: float,
    *,
    max_step_rad: float = 0.22,
) -> int:
    """Fallback smooth joint-space interpolation back to home_qpos when IK path planning fails."""
    before = len(executor.actions)
    meas = robot_measurements(env.robot)
    q_cur = meas["actual_joint_vector"].astype(float).copy()
    sl = slice(0, 6) if arm == "left" else slice(7, 13)
    g_idx = 6 if arm == "left" else 13
    q_start = q_cur[sl].copy()
    max_diff = float(np.max(np.abs(target_q6 - q_start)))
    n_steps = max(2, min(18, int(np.ceil(max_diff / max_step_rad))))
    for i in range(1, n_steps + 1):
        if env.eval_success or len(executor.actions) >= executor.maximum_controls:
            break
        alpha = i / n_steps
        cmd = executor.held_robot_target()
        cmd[sl] = (1.0 - alpha) * q_start + alpha * target_q6
        cmd[g_idx] = float(target_gripper)
        executor.control(cmd)
    return len(executor.actions) - before


def _safe_lift_arm(env: Any, executor: NativeExecutor, arm: str, *, lift_m: float = 0.075, min_clear_z_m: float = 0.90) -> bool:
    """Safely lift a low arm vertically before retracting across the tabletop."""
    pose = np.asarray(env.get_arm_pose(arm), dtype=float)
    if pose[2] >= min_clear_z_m:
        return False
    target_xyz = pose[:3].copy()
    target_xyz[2] = min(1.06, max(pose[2] + lift_m, min_clear_z_m))
    try:
        execute_move_with_ik_fallback(
            env, executor, arm, target_xyz, pose[3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
        )
        return True
    except PlanningFailure:
        return False


def _return_arm_home(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    *,
    init_qpos: np.ndarray | None = None,
    open_gripper: bool = True,
) -> dict[str, Any]:
    """Safely lift, open (optional), and return one arm to step=0 canonical home manifold."""
    controls_before = len(executor.actions)
    if open_gripper:
        ap = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
        if ap < 0.80:
            executor.primitive(env.open_gripper(arm))

    lifted = _safe_lift_arm(env, executor, arm)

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

    method = "ik_original_pose"
    try:
        execute_move_with_ik_fallback(env, executor, arm, orig_pose[:3], orig_pose[3:])
        # Snap gently to exact home_q6 if residual joint error > 0.08 rad so camera view is 100% canonical.
        cur_q6 = robot_measurements(env.robot)["actual_joint_vector"][sl]
        if float(np.max(np.abs(cur_q6 - home_q6))) > 0.08:
            _smooth_joint_reset_arm(env, executor, arm, home_q6, 1.0 if open_gripper else 0.0)
            method = "ik_plus_joint_align"
    except PlanningFailure:
        _smooth_joint_reset_arm(env, executor, arm, home_q6, 1.0 if open_gripper else 0.0)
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


def _infer_active_arm(env: Any, active_arm: str | None) -> str:
    if active_arm in ("left", "right"):
        return active_arm
    meas = robot_measurements(env.robot)
    l_ap, r_ap = float(meas["actual_gripper_normalized"][0]), float(meas["actual_gripper_normalized"][1])
    # Prefer an arm that is holding an object (partially closed aperture) or closer to tabletop.
    l_hold = 0.03 <= l_ap <= 0.85
    r_hold = 0.03 <= r_ap <= 0.85
    if l_hold and not r_hold:
        return "left"
    if r_hold and not l_hold:
        return "right"
    l_z = float(env.get_arm_pose("left")[2])
    r_z = float(env.get_arm_pose("right")[2])
    return "left" if l_z <= r_z else "right"


def canonical_handoff_reset(
    env: Any,
    executor: NativeExecutor,
    mode: str = "table_repaired",
    *,
    active_arm: str | None = None,
    focus_xyz_mm: list[float] | None = None,
    init_qpos: np.ndarray | None = None,
) -> dict[str, Any]:
    """Return arms to a canonical visual manifold before handing control back to vision-only ACT.

    Modes:
      - 'table_repaired': both arms safely lift, open, and return to step=0 home_qpos.
      - 'pregrasp_aligned': non-active arm returns home; active arm hovers in a canonical corridor
        above focus_xyz_mm with neutral wrist orientation so wrist view stays in-distribution.
      - 'in_hand_lifted': non-active arm returns home; holding arm keeps gripper CLOSED and lifts
        to a central carrying height with level front-facing wrist pose.
    """
    if mode not in VALID_HANDOFF_MODES:
        raise ValueError(f"Unsupported handoff mode {mode!r}; expected one of {VALID_HANDOFF_MODES}")

    controls_before = len(executor.actions)
    details: dict[str, Any] = {"mode": mode, "completed_during_reset": False}

    try:
        if mode == "table_repaired":
            # Lift whichever arm is lower first to reduce collision risk, then return both to home.
            l_z = float(env.get_arm_pose("left")[2])
            r_z = float(env.get_arm_pose("right")[2])
            order = ("left", "right") if l_z <= r_z else ("right", "left")
            arm_logs = {}
            for arm in order:
                if env.eval_success or len(executor.actions) >= executor.maximum_controls:
                    break
                arm_logs[arm] = _return_arm_home(env, executor, arm, init_qpos=init_qpos, open_gripper=True)
            details["arms"] = arm_logs

        elif mode == "pregrasp_aligned":
            act_arm = _infer_active_arm(env, active_arm)
            other_arm = "right" if act_arm == "left" else "left"
            details["active_arm"] = act_arm
            details["inactive_arm_reset"] = _return_arm_home(
                env, executor, other_arm, init_qpos=init_qpos, open_gripper=True
            )
            if not env.eval_success and len(executor.actions) < executor.maximum_controls:
                # Open active arm if closed and position cleanly above focus_xyz_mm in canonical top corridor.
                ap = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if act_arm == "left" else 1])
                if ap < 0.75:
                    executor.primitive(env.open_gripper(act_arm))
                cur_ee = np.asarray(env.get_arm_pose(act_arm), dtype=float)
                if focus_xyz_mm is not None:
                    focus_m = np.asarray(focus_xyz_mm, dtype=float) / 1000.0
                    hover_tcp_m = np.array(
                        [
                            float(np.clip(focus_m[0], -0.35, 0.35)),
                            float(np.clip(focus_m[1], -0.30, 0.25)),
                            float(np.clip(max(focus_m[2] + 0.09, 0.86), 0.86, 1.00)),
                        ]
                    )
                else:
                    hover_tcp_m = np.array(
                        [
                            float(np.clip(cur_ee[0], -0.35, 0.35)),
                            float(np.clip(cur_ee[1], -0.30, 0.25)),
                            0.90,
                        ]
                    )
                rot_top = canonical_approach_rotation(env, act_arm, approach="top")
                app_dir = rot_top.as_matrix()[:, 0]
                ee_goal = hover_tcp_m - TCP_OFFSET_M * app_dir
                ee_goal[2] = float(np.clip(ee_goal[2], 0.92, 1.08))
                try:
                    p = execute_move_with_ik_fallback(
                        env, executor, act_arm, ee_goal, _rot_to_quat_wxyz(rot_top), approach_dir_world=app_dir
                    )
                    details["active_arm_align"] = {"status": "ok", "ik_candidate": p["candidate_label"]}
                except PlanningFailure as exc:
                    details["active_arm_align"] = {"status": "fallback_home", "error": str(exc)[:160]}
                    details["active_arm_home_fallback"] = _return_arm_home(
                        env, executor, act_arm, init_qpos=init_qpos, open_gripper=True
                    )

        elif mode == "in_hand_lifted":
            act_arm = _infer_active_arm(env, active_arm)
            other_arm = "right" if act_arm == "left" else "left"
            details["active_arm"] = act_arm
            details["inactive_arm_reset"] = _return_arm_home(
                env, executor, other_arm, init_qpos=init_qpos, open_gripper=True
            )
            if not env.eval_success and len(executor.actions) < executor.maximum_controls:
                # Keep holding gripper CLOSED; lift to central carrying height with level home-like orientation.
                cur_ee = np.asarray(env.get_arm_pose(act_arm), dtype=float)
                orig_pose = np.asarray(
                    env.robot.left_original_pose if act_arm == "left" else env.robot.right_original_pose,
                    dtype=float,
                )
                target_x = float(np.clip(cur_ee[0], -0.22, 0.22))
                target_y = float(np.clip(cur_ee[1], -0.26, 0.10))
                target_z = float(np.clip(max(cur_ee[2] + 0.08, 0.96), 0.94, 1.05))
                carry_xyz = np.array([target_x, target_y, target_z], dtype=float)
                try:
                    p = execute_move_with_ik_fallback(
                        env,
                        executor,
                        act_arm,
                        carry_xyz,
                        orig_pose[3:],
                        approach_dir_world=np.array([0.0, 0.0, -1.0]),
                    )
                    details["carry_lift"] = {"status": "ok", "ik_candidate": p["candidate_label"], "target_xyz_mm": (carry_xyz * 1000.0).round(1).tolist()}
                except PlanningFailure:
                    # Keep current orientation if re-orienting while lifted hits joint limits
                    try:
                        p = execute_move_with_ik_fallback(
                            env, executor, act_arm, carry_xyz, cur_ee[3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
                        )
                        details["carry_lift"] = {"status": "ok_keep_ori", "ik_candidate": p["candidate_label"]}
                    except PlanningFailure as exc:
                        details["carry_lift"] = {"status": "skipped_plan_fail", "error": str(exc)[:160]}

    except TaskCompleted:
        details["completed_during_reset"] = True

    details["native_controls"] = len(executor.actions) - controls_before
    details["final_native_step"] = int(env.take_action_cnt)
    return details
