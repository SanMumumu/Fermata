"""Harness v2.2 execution engine: adds place_3d primitive and blocks mid-air handoffs."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rua_dualmode.sim.robotwin.feedback_visual import triangulate
from rua_dualmode.harness.executor import MIN_SAFE_EE_Z_M, MIN_SAFE_TCP_Z_M, TCP_OFFSET_M, _aperture_deltas, _arm_reach_hint, _ee_displacement_mm, _execute_planned_positions, _grasp_approach_candidates, _plan_batch_safe, _plan_single, _quat_wxyz_to_rot, _rot_to_quat_wxyz, _trajectory_joint_length, execute_nudge_3d, public_observe_v21 as public_observe_v22
from rua_dualmode.harness.guards import LoopGuardStateV21
from rua_dualmode.harness.v2_2.ground import OpenVocabGrounderV22, decode_grounding_v22
from rua_dualmode.harness.v2_2.handoff import arm_is_holding_in_midair
from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements

PHYSICAL_ACTION_TOOLS_V22 = frozenset({"move", "move_to", "gripper", "grasp_3d", "place_3d", "nudge_3d"})


def _trim_planned_positions_v22(positions: np.ndarray) -> np.ndarray:
    """Strip trailing zero-padded or stationary hold rows produced by CuRobo plan_batch."""
    pos = np.asarray(positions, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 6 or len(pos) <= 1:
        return pos
    start_norm = float(np.linalg.norm(pos[0]))
    while len(pos) > 2:
        tail_norm = float(np.linalg.norm(pos[-1]))
        if start_norm > 0.05 and tail_norm < 1e-6:
            pos = pos[:-1]
            continue
        if float(np.max(np.abs(pos[-1] - pos[-2]))) < 1e-5:
            pos = pos[:-1]
            continue
        break
    return pos


def plan_with_ik_fallback_v22(
    env: Any,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
) -> dict[str, Any]:
    """Fast 1-shot fixed-batch IK fallback (avoids repeated CuRobo CUDA-graph batch-size resets).

    Tries exact pose first via single-goal CUDA graph (~0.15s). On failure, evaluates a single
    fixed-size batch of 10 prioritized fallback candidates (exact symmetry/angle tweaks, current
    orientation, 15mm approach backoff, +15mm Z clearance) in ONE batch call, trims batch-padded
    tail rows, and refines the winning pose via _plan_single when feasible.
    """
    tick = perf_counter()
    xyz = np.asarray(target_xyz_m, dtype=float)
    q0 = np.asarray(target_quat_wxyz, dtype=float)
    exact_pose = np.concatenate([xyz, q0])

    plan0 = _plan_single(env, arm, exact_pose)
    if plan0.get("status") == "Success" and len(plan0.get("position", [])) > 0:
        pos0 = _trim_planned_positions_v22(np.asarray(plan0["position"], dtype=float))
        return {
            "success": True,
            "fallback_used": False,
            "candidate_label": "exact",
            "tier": -1,
            "target_pose": exact_pose,
            "positions": pos0,
            "path_len_rad": round(_trajectory_joint_length(pos0), 4),
            "candidates_tried": 1,
            "candidates_succeeded": 1,
            "planning_seconds": round(perf_counter() - tick, 4),
        }

    r_base = _quat_wxyz_to_rot(q0)
    app = r_base.as_matrix()[:, 0] if approach_dir_world is None else np.asarray(approach_dir_world, dtype=float)
    anorm = float(np.linalg.norm(app))
    app = app / anorm if anorm > 1e-6 else np.array([0.0, 0.0, -1.0])
    curr_pose = np.asarray(env.get_arm_pose(arm), dtype=float)

    p_back = xyz - 0.015 * app
    p_lift = xyz + np.array([0.0, 0.0, 0.015])
    # Exactly 10 candidates (fixed batch size -> stable CuRobo execution, ~10x faster on failure)
    cands: list[tuple[str, int, np.ndarray]] = [
        ("exact_flip_x180", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("x", 180.0, degrees=True))])),
        ("exact_flip_z180", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", 180.0, degrees=True))])),
        ("exact_pitch_p20", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("y", 20.0, degrees=True))])),
        ("exact_pitch_m20", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("y", -20.0, degrees=True))])),
        ("exact_yaw_p20", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", 20.0, degrees=True))])),
        ("exact_yaw_m20", 0, np.concatenate([xyz, _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", -20.0, degrees=True))])),
        ("exact_keep_curr_ori", 0, np.concatenate([xyz, curr_pose[3:]])),
        ("back15mm_orig", 1, np.concatenate([p_back, q0])),
        ("back15mm_flip_x180", 1, np.concatenate([p_back, _rot_to_quat_wxyz(r_base * Rotation.from_euler("x", 180.0, degrees=True))])),
        ("lift15mm_orig", 2, np.concatenate([p_lift, q0])),
    ]
    results = _plan_batch_safe(env, arm, [c[2] for c in cands])
    hits = []
    for (label, tier, pose7), res in zip(cands, results):
        if res.get("status") == "Success" and res.get("position") is not None and len(res["position"]) > 0:
            pos = _trim_planned_positions_v22(np.asarray(res["position"], dtype=float))
            if pos.ndim == 2 and pos.shape[1] == 6 and len(pos) > 0:
                hits.append(((tier, _trajectory_joint_length(pos)), label, tier, pose7, pos))

    if not hits:
        return {
            "success": False,
            "fallback_used": True,
            "candidate_label": "none",
            "tier": -1,
            "target_pose": exact_pose,
            "positions": None,
            "path_len_rad": None,
            "candidates_tried": 1 + len(cands),
            "candidates_succeeded": 0,
            "planning_seconds": round(perf_counter() - tick, 4),
        }
    hits.sort(key=lambda item: item[0])
    (_, plen), label, tier, pose7, pos = hits[0]
    try:
        single_replan = _plan_single(env, arm, pose7)
        if single_replan.get("status") == "Success" and len(single_replan.get("position", [])) > 0:
            spos = _trim_planned_positions_v22(np.asarray(single_replan["position"], dtype=float))
            if spos.ndim == 2 and spos.shape[1] == 6 and len(spos) > 0:
                pos = spos
                plen = _trajectory_joint_length(pos)
    except Exception:
        pass
    return {
        "success": True,
        "fallback_used": True,
        "candidate_label": label,
        "tier": tier,
        "target_pose": pose7,
        "positions": pos,
        "path_len_rad": round(plen, 4),
        "candidates_tried": 1 + len(cands),
        "candidates_succeeded": len(hits),
        "planning_seconds": round(perf_counter() - tick, 4),
    }


def _execute_planned_positions_v22(
    executor: NativeExecutor,
    arm: str,
    positions: np.ndarray,
) -> int:
    """Execute a 6-DOF planned trajectory through NativeExecutor with budget-safe early stop."""
    positions = _trim_planned_positions_v22(np.asarray(positions, dtype=float))
    assert positions.ndim == 2 and positions.shape[1] == 6 and len(positions) > 0
    indices = list(range(executor.stride, len(positions), executor.stride))
    if not indices or indices[-1] != len(positions) - 1:
        indices.append(len(positions) - 1)
    before = len(executor.actions)
    target = executor.held_robot_target()
    sl = slice(0, 6) if arm == "left" else slice(7, 13)
    for idx in indices:
        if _budget_remaining(executor) <= 0 or executor.env.eval_success:
            break
        target[sl] = positions[idx]
        executor.control(target)
        if executor.env.eval_success:
            break
    return len(executor.actions) - before


def _budget_remaining(executor: NativeExecutor) -> int:
    return min(
        executor.maximum_controls - len(executor.actions),
        int(executor.env.step_lim) - int(executor.env.take_action_cnt),
    )


def _safe_gripper_primitive_v22(env: Any, executor: NativeExecutor, arm: str, state: str) -> int:
    """Execute open/close gripper command + up to 12 settle controls with strict step_lim guards."""
    if _budget_remaining(executor) <= 0 or env.eval_success:
        return 0
    before = len(executor.actions)
    prim = env.open_gripper(arm) if state == "open" else env.close_gripper(arm)
    _, actions = prim
    for action in actions:
        if _budget_remaining(executor) <= 0 or env.eval_success:
            break
        side = str(action.arm_tag)
        target = executor.actions[-1].copy() if executor.actions else executor.held_robot_target()
        target[6 if side == "left" else 13] = float(action.target_gripper_pos)
        executor.control(target)
        previous = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if side == "left" else 1])
        stable = 0
        for _ in range(12):
            if _budget_remaining(executor) <= 0 or env.eval_success:
                break
            executor.control(target)
            current = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if side == "left" else 1])
            stable = stable + 1 if abs(current - previous) < 0.005 else 0
            previous = current
            if stable >= 3:
                break
    return len(executor.actions) - before


def execute_move_with_ik_fallback_v22(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
) -> dict[str, Any]:
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before motion")
    plan = plan_with_ik_fallback_v22(env, arm, target_xyz_m, target_quat_wxyz, approach_dir_world=approach_dir_world)
    if not plan["success"]:
        raise PlanningFailure(f"{arm} plan status Fail (all {plan['candidates_tried']} IK candidates failed)")
    controls = _execute_planned_positions_v22(executor, arm, plan["positions"])
    plan["native_controls"] = controls
    return plan


def execute_grasp_3d_v22(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    xyz_mm: list[float],
    *,
    approach: str = "top",
    rpy_deg: list[float] | None = None,
    lift_mm: float = 60.0,
    pregrasp_offset_mm: float = 80.0,
) -> dict[str, Any]:
    """Fast composite 3D grasp primitive with automatic 45-deg tilted-front fallback (max 3 approaches)."""
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before grasp_3d")
    controls_before = len(executor.actions)
    tcp_target_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    tcp_target_m[2] = max(tcp_target_m[2], MIN_SAFE_TCP_Z_M)

    if (arm == "left" and tcp_target_m[0] > 0.22) or (arm == "right" and tcp_target_m[0] < -0.22):
        raise PlanningFailure(
            f"{arm} grasp_3d target xyz_mm={np.round(tcp_target_m * 1000, 1).tolist()} is laterally out of reach. "
            + _arm_reach_hint(arm, tcp_target_m)
        )

    meas0 = robot_measurements(env.robot)
    ap0 = float(meas0["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 < 0.75:
        _safe_gripper_primitive_v22(env, executor, arm, "open")

    all_cands = _grasp_approach_candidates(env, arm, tcp_target_m, approach=approach, rpy_deg=rpy_deg)
    # Keep top 3 distinct approaches (requested -> tilted_front_45 -> tilted_front_45_yaw) for bounded latency
    approach_cands = all_cands[:3]

    pre_plan = None
    grasp_plan = None
    chosen_approach = None
    tried_approaches: list[str] = []
    pre_off_m = float(np.clip(pregrasp_offset_mm, 30.0, 140.0)) / 1000.0

    for app_label, rot_nom in approach_cands:
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        tried_approaches.append(app_label)
        app_dir = rot_nom.as_matrix()[:, 0]
        ee_grasp_m = tcp_target_m - TCP_OFFSET_M * app_dir
        ee_grasp_m[2] = max(ee_grasp_m[2], MIN_SAFE_EE_Z_M)
        ee_pre_m = ee_grasp_m - pre_off_m * app_dir
        ee_pre_m[2] = max(ee_pre_m[2], MIN_SAFE_EE_Z_M + 0.04)

        cand_pre = plan_with_ik_fallback_v22(env, arm, ee_pre_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir)
        if not cand_pre["success"]:
            continue
        _execute_planned_positions_v22(executor, arm, cand_pre["positions"])
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        resolved_quat = cand_pre["target_pose"][3:]
        resolved_app = _quat_wxyz_to_rot(resolved_quat).as_matrix()[:, 0]
        ee_grasp_aligned = tcp_target_m - TCP_OFFSET_M * resolved_app
        ee_grasp_aligned[2] = max(ee_grasp_aligned[2], MIN_SAFE_EE_Z_M)

        cand_grasp = plan_with_ik_fallback_v22(env, arm, ee_grasp_aligned, resolved_quat, approach_dir_world=resolved_app)
        if cand_grasp["success"]:
            _execute_planned_positions_v22(executor, arm, cand_grasp["positions"])
            pre_plan = cand_pre
            grasp_plan = cand_grasp
            chosen_approach = app_label
            break

    if chosen_approach is None or pre_plan is None or grasp_plan is None:
        raise PlanningFailure(
            f"{arm} grasp_3d failed across approaches {tried_approaches} at xyz_mm={np.round(tcp_target_m * 1000, 1).tolist()}. "
            + _arm_reach_hint(arm, tcp_target_m)
        )

    _safe_gripper_primitive_v22(env, executor, arm, "close")
    ap_after_close = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])

    lifted = False
    lift_m = float(np.clip(lift_mm, 0.0, 180.0)) / 1000.0
    if lift_m >= 0.015 and not env.eval_success and _budget_remaining(executor) > 0:
        ee_now = np.asarray(env.get_arm_pose(arm), dtype=float)
        ee_lift_m = ee_now[:3] + np.array([0.0, 0.0, lift_m])
        try:
            execute_move_with_ik_fallback_v22(
                env, executor, arm, ee_lift_m, grasp_plan["target_pose"][3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
            )
            lifted = True
        except PlanningFailure:
            lifted = False

    ap_after_lift = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    return {
        "status": "ok",
        "arm": arm,
        "approach_used": chosen_approach,
        "pregrasp_ik": pre_plan["candidate_label"],
        "grasp_ik": grasp_plan["candidate_label"],
        "lifted": lifted,
        "aperture_before": round(ap0, 4),
        "aperture_after_close": round(ap_after_close, 4),
        "aperture_after_lift": round(ap_after_lift, 4),
        "grasp_confirmed_nonzero_aperture": bool(0.05 < ap_after_lift < 0.90),
        "native_controls": len(executor.actions) - controls_before,
    }


_execute_planned_positions = _execute_planned_positions_v22
plan_with_ik_fallback = plan_with_ik_fallback_v22
execute_move_with_ik_fallback = execute_move_with_ik_fallback_v22
execute_grasp_3d = execute_grasp_3d_v22


def execute_place_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    dest_xyz_mm: list[float],
    *,
    clearance_mm: float = 120.0,
    approach: str = "top",
    release: bool = True,
) -> dict[str, Any]:
    """Composite 3D placement primitive targeting fingertip TCP.

    Sequence:
      1. Safe vertical lift to max(curr_tcp_z + 40mm, dest_z + clearance_mm) keeping current wrist orientation.
      2. Horizontal transit directly above dest_xyz_mm at clearance height (multi-candidate IK fallback).
      3. Smooth descent to dest_xyz_mm (with gentle +15mm drop-height fallback if exact low z hits limits).
      4. Optional open_gripper + settle wait (release=True).
      5. Safe vertical retract (+80mm) to clear the placed object cleanly.
    """
    controls_before = len(executor.actions)
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before place_3d")
    dest_tcp_m = np.asarray(dest_xyz_mm, dtype=float) / 1000.0
    dest_tcp_m[2] = max(dest_tcp_m[2], MIN_SAFE_TCP_Z_M)
    clearance_m = float(np.clip(clearance_mm, 50.0, 220.0)) / 1000.0

    # Fast lateral reachability guard: ALOHA arms cannot reach far past the opposite table half.
    if (arm == "left" and dest_tcp_m[0] > 0.22) or (arm == "right" and dest_tcp_m[0] < -0.22):
        other = "right" if arm == "left" else "left"
        raise PlanningFailure(
            f"{arm} arm cannot reach dest_xyz_mm={np.round(dest_tcp_m * 1000, 1).tolist()} laterally; "
            f"use the {other} arm or place closer to center"
        )

    cur_ee = np.asarray(env.get_arm_pose(arm), dtype=float)
    cur_rot = _quat_wxyz_to_rot(cur_ee[3:])
    cur_app = cur_rot.as_matrix()[:, 0]
    cur_tcp_z = float((cur_ee[:3] + TCP_OFFSET_M * cur_app)[2])

    # 1. Safe vertical lift before horizontal transit so held object clears rims/containers.
    safe_tcp_z = float(np.clip(max(cur_tcp_z + 0.04, dest_tcp_m[2] + clearance_m), 0.88, 1.06))
    lifted_before_transit = False
    lift_delta_z = safe_tcp_z - cur_tcp_z
    if lift_delta_z > 0.025 and not env.eval_success:
        lift_ee = cur_ee[:3].copy()
        lift_ee[2] = float(np.clip(cur_ee[2] + lift_delta_z, MIN_SAFE_EE_Z_M, 1.12))
        try:
            execute_move_with_ik_fallback(
                env, executor, arm, lift_ee, cur_ee[3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
            )
            lifted_before_transit = True
        except PlanningFailure:
            lifted_before_transit = False

    # 2. Lean ordered placement orientations (max 3: requested -> keep_curr_ori -> tilted_front_45).
    cur_ee_now = np.asarray(env.get_arm_pose(arm), dtype=float)
    base_cands = _grasp_approach_candidates(env, arm, dest_tcp_m, approach=approach)
    place_cands: list[tuple[str, Rotation]] = [
        base_cands[0],
        ("keep_curr_ori", _quat_wxyz_to_rot(cur_ee_now[3:])),
    ]
    if len(base_cands) > 1:
        place_cands.append(base_cands[1])

    transit_plan = None
    place_plan = None
    chosen_approach = None
    tried: list[str] = []
    descent_orientations_tried = 0

    for app_label, rot_nom in place_cands:
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        tried.append(app_label)
        app_dir = rot_nom.as_matrix()[:, 0]
        above_tcp_m = np.array([dest_tcp_m[0], dest_tcp_m[1], safe_tcp_z], dtype=float)
        above_ee_m = above_tcp_m - TCP_OFFSET_M * app_dir
        above_ee_m[2] = float(np.clip(above_ee_m[2], MIN_SAFE_EE_Z_M + 0.05, 1.14))

        cand_transit = plan_with_ik_fallback(
            env, arm, above_ee_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir
        )
        if not cand_transit["success"]:
            continue

        _execute_planned_positions_v22(executor, arm, cand_transit["positions"])
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        res_quat = cand_transit["target_pose"][3:]
        res_app = _quat_wxyz_to_rot(res_quat).as_matrix()[:, 0]
        descent_orientations_tried += 1

        # 3. Smooth descent to destination TCP height (exact, then +30mm gentle drop fallback).
        desc_hit = None
        for z_margin_m in (0.0, 0.030):
            if env.eval_success or _budget_remaining(executor) <= 0:
                break
            place_tcp = dest_tcp_m.copy()
            place_tcp[2] = max(MIN_SAFE_TCP_Z_M, dest_tcp_m[2] + z_margin_m)
            place_ee = place_tcp - TCP_OFFSET_M * res_app
            place_ee[2] = max(place_ee[2], MIN_SAFE_EE_Z_M)
            cand_desc = plan_with_ik_fallback(env, arm, place_ee, res_quat, approach_dir_world=res_app)
            if cand_desc["success"]:
                _execute_planned_positions_v22(executor, arm, cand_desc["positions"])
                desc_hit = cand_desc
                break

        if desc_hit is not None:
            transit_plan = cand_transit
            place_plan = desc_hit
            chosen_approach = app_label
            break
        if descent_orientations_tried >= 2:
            break

    if chosen_approach is None or transit_plan is None or place_plan is None:
        other = "right" if arm == "left" else "left"
        hint = f" (consider {other} arm)" if ((arm == "left" and dest_tcp_m[0] > 0.05) or (arm == "right" and dest_tcp_m[0] < -0.05)) else ""
        raise PlanningFailure(
            f"{arm} place_3d failed across approaches {tried} at dest_xyz_mm={np.round(dest_tcp_m * 1000, 1).tolist()}{hint}"
        )

    # 4. Release gripper and settle cleanly.
    released = False
    ap_after = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if release and not env.eval_success and _budget_remaining(executor) > 0:
        if ap_after < 0.82:
            _safe_gripper_primitive_v22(env, executor, arm, "open")
            released = True
            ap_after = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])

    # 5. Safe vertical retract (+80mm) to clear the placed object without toppling it.
    retracted = False
    if not env.eval_success and _budget_remaining(executor) > 0:
        ee_now = np.asarray(env.get_arm_pose(arm), dtype=float)
        retract_ee = ee_now[:3] + np.array([0.0, 0.0, 0.080])
        retract_ee[2] = min(retract_ee[2], 1.12)
        try:
            execute_move_with_ik_fallback(
                env, executor, arm, retract_ee, place_plan["target_pose"][3:], approach_dir_world=np.array([0.0, 0.0, -1.0])
            )
            retracted = True
        except PlanningFailure:
            retracted = False

    return {
        "status": "ok",
        "arm": arm,
        "approach_used": chosen_approach,
        "lifted_before_transit": lifted_before_transit,
        "transit_ik": transit_plan["candidate_label"],
        "place_ik": place_plan["candidate_label"],
        "released": released,
        "retracted": retracted,
        "aperture_after_release": round(ap_after, 4),
        "native_controls": len(executor.actions) - controls_before,
    }


class GenericToolExecutorV22:
    """Executes Harness v2.2 calls (with place_3d + mid-air handoff guard) via NativeExecutor."""

    def __init__(
        self,
        env: Any,
        executor: NativeExecutor,
        guard: LoopGuardStateV21,
        grounder: OpenVocabGrounderV22 | None = None,
        init_qpos: np.ndarray | None = None,
    ) -> None:
        self.env = env
        self.executor = executor
        self.guard = guard
        self.grounder = grounder
        self.init_qpos = None if init_qpos is None else np.asarray(init_qpos, dtype=float).copy()
        self.last_ground_queries: list[str] = []
        self.last_ground_world_mm: dict[str, list[float]] = {}
        self.last_round_robot: dict[str, Any] | None = None
        self.return_act_request: dict[str, Any] | None = None

    def execute_round(
        self,
        calls: list[dict[str, Any]],
        snapshot: dict[str, Any],
        round_index: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None, bool]:
        receipts: list[dict[str, Any]] = []
        dup_err = self.guard.check_duplicate_no_progress(calls)
        if dup_err is not None:
            receipts.append(
                {"round": round_index, "tool": "guard", "status": "rejected_duplicate", "error": dup_err, "native_controls": 0}
            )
            self.guard.record_round_outcome(
                calls, max_ee_disp_mm=0.0, max_aperture_delta=0.0, executed_physical_actions=0
            )
            return receipts, snapshot, None, False

        round_start_robot = snapshot["robot"]
        current_snap = snapshot
        return_spec: dict[str, Any] | None = None
        completed = False
        physical_actions_executed = 0

        for call in calls:
            tool = call["tool"]
            controls_before = len(self.executor.actions)
            try:
                if tool == "observe":
                    current_snap = public_observe_v22(self.env)
                    receipts.append({"round": round_index, "tool": "observe", "status": "ok", "native_controls": 0})

                elif tool == "ground":
                    if self.grounder is None:
                        raise RuntimeError("SAM3 v2.2 grounder is not attached")
                    queries = call["queries"]
                    raw = self.grounder.query(queries, current_snap["images"])
                    decoded = decode_grounding_v22(raw, current_snap, queries)
                    self.last_ground_queries = list(queries)
                    for q, info in decoded.items():
                        if "world_xyz_mm" in info:
                            self.last_ground_world_mm[q] = info["world_xyz_mm"]
                    receipts.append(
                        {"round": round_index, "tool": "ground", "status": "ok", "targets": decoded, "native_controls": 0}
                    )

                elif tool == "locate":
                    px_map = {cam: np.asarray(pt, dtype=float) for cam, pt in call["pixels"].items()}
                    multi = triangulate(px_map, current_snap["projection"])
                    if multi is None:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "locate",
                                "status": "triangulation_failed",
                                "error": "Rays did not triangulate within 7px reprojection / 10deg angle",
                                "native_controls": 0,
                            }
                        )
                    else:
                        w_m = np.asarray(multi["world_xyz_m"], dtype=float)
                        w_mm = (w_m * 1000.0).round(1).tolist()
                        l_mm = np.asarray(current_snap["robot"]["left_ee_xyz_mm"], dtype=float)
                        r_mm = np.asarray(current_snap["robot"]["right_ee_xyz_mm"], dtype=float)
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "locate",
                                "status": "ok",
                                "world_xyz_mm": w_mm,
                                "rel_left_mm": (np.asarray(w_mm) - l_mm).round(1).tolist(),
                                "rel_right_mm": (np.asarray(w_mm) - r_mm).round(1).tolist(),
                                "native_controls": 0,
                            }
                        )

                elif tool == "move":
                    arm = call["arm"]
                    delta_mm = call["delta_mm"]
                    rot_deg = call["rot_deg"]
                    err = self.guard.check_move_non_trivial(delta_mm, rot_deg)
                    if err is not None:
                        receipts.append(
                            {"round": round_index, "tool": "move", "arm": arm, "status": "rejected_zero_motion", "error": err, "native_controls": 0}
                        )
                        continue
                    before_xyz = np.asarray(current_snap["robot"][f"{arm}_ee_xyz_mm"], dtype=float)
                    curr_pose = np.asarray(self.env.get_arm_pose(arm), dtype=float)
                    target_xyz_m = curr_pose[:3] + np.asarray(delta_mm, dtype=float) / 1000.0
                    if np.linalg.norm(rot_deg) > 1e-3:
                        delta_r = Rotation.from_rotvec(rot_deg, degrees=True)
                        target_quat = _rot_to_quat_wxyz(delta_r * _quat_wxyz_to_rot(curr_pose[3:]))
                    else:
                        target_quat = curr_pose[3:]
                    plan = execute_move_with_ik_fallback(
                        self.env, self.executor, arm, target_xyz_m, target_quat
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    after_xyz = np.asarray(current_snap["robot"][f"{arm}_ee_xyz_mm"], dtype=float)
                    actual_delta = after_xyz - before_xyz
                    residual = float(np.linalg.norm(actual_delta - np.asarray(delta_mm, dtype=float)))
                    receipts.append(
                        {
                            "round": round_index,
                            "tool": "move",
                            "arm": arm,
                            "status": "ok",
                            "native_controls": len(self.executor.actions) - controls_before,
                            "ee_disp_mm": round(float(np.linalg.norm(actual_delta)), 1),
                            "residual_mm": round(residual, 1),
                            "ik_candidate": plan["candidate_label"],
                        }
                    )

                elif tool == "move_to":
                    arm = call["arm"]
                    xyz_mm = call["xyz_mm"]
                    rpy_deg = call["rpy_deg"]
                    before_xyz = np.asarray(current_snap["robot"][f"{arm}_ee_xyz_mm"], dtype=float)
                    err = self.guard.check_move_to_non_trivial(xyz_mm, before_xyz.tolist(), rpy_deg)
                    if err is not None:
                        receipts.append(
                            {"round": round_index, "tool": "move_to", "arm": arm, "status": "rejected_zero_motion", "error": err, "native_controls": 0}
                        )
                        continue
                    curr_pose = np.asarray(self.env.get_arm_pose(arm), dtype=float)
                    if rpy_deg is not None:
                        target_quat = _rot_to_quat_wxyz(Rotation.from_euler("xyz", rpy_deg, degrees=True))
                    else:
                        target_quat = curr_pose[3:]
                    plan = execute_move_with_ik_fallback(
                        self.env, self.executor, arm, np.asarray(xyz_mm, dtype=float) / 1000.0, target_quat
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    after_xyz = np.asarray(current_snap["robot"][f"{arm}_ee_xyz_mm"], dtype=float)
                    residual = float(np.linalg.norm(after_xyz - np.asarray(xyz_mm, dtype=float)))
                    receipts.append(
                        {
                            "round": round_index,
                            "tool": "move_to",
                            "arm": arm,
                            "status": "ok",
                            "native_controls": len(self.executor.actions) - controls_before,
                            "ee_disp_mm": round(float(np.linalg.norm(after_xyz - before_xyz)), 1),
                            "residual_mm": round(residual, 1),
                            "ik_candidate": plan["candidate_label"],
                        }
                    )

                elif tool == "gripper":
                    arm = call["arm"]
                    state = call["state"]
                    err = self.guard.check_redundant_gripper(arm, state, current_snap["robot"])
                    if err is not None:
                        receipts.append(
                            {"round": round_index, "tool": "gripper", "arm": arm, "status": "rejected_redundant_gripper", "error": err, "native_controls": 0}
                        )
                        continue
                    ap_before = current_snap["robot"][f"{arm}_gripper_aperture"]
                    _safe_gripper_primitive_v22(self.env, self.executor, arm, state)
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    ap_after = current_snap["robot"][f"{arm}_gripper_aperture"]
                    receipts.append(
                        {
                            "round": round_index,
                            "tool": "gripper",
                            "arm": arm,
                            "status": "ok",
                            "native_controls": len(self.executor.actions) - controls_before,
                            "aperture_before": ap_before,
                            "aperture_after": ap_after,
                        }
                    )

                elif tool == "grasp_3d":
                    res = execute_grasp_3d(
                        self.env,
                        self.executor,
                        call["arm"],
                        call["xyz_mm"],
                        approach=call.get("approach", "top"),
                        rpy_deg=call.get("rpy_deg"),
                        lift_mm=float(call.get("lift_mm", 60.0)),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    receipts.append({"round": round_index, "tool": "grasp_3d", **res})

                elif tool == "place_3d":
                    res = execute_place_3d(
                        self.env,
                        self.executor,
                        call["arm"],
                        call["dest_xyz_mm"],
                        clearance_mm=float(call.get("clearance_mm", 120.0)),
                        approach=call.get("approach", "top"),
                        release=bool(call.get("release", True)),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    receipts.append({"round": round_index, "tool": "place_3d", **res})

                elif tool == "nudge_3d":
                    res = execute_nudge_3d(
                        self.env,
                        self.executor,
                        call["arm"],
                        call["start_xyz_mm"],
                        call["delta_mm"],
                        approach=call.get("approach", "top"),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v22(self.env)
                    receipts.append({"round": round_index, "tool": "nudge_3d", **res})

                elif tool == "verify":
                    current_snap = public_observe_v22(self.env)
                    ref_robot = self.last_round_robot or round_start_robot
                    ld, rd = _ee_displacement_mm(ref_robot, current_snap["robot"])
                    la, ra = _aperture_deltas(ref_robot, current_snap["robot"])
                    vdelta: dict[str, Any] = {
                        "left_ee_disp_mm": round(ld, 1),
                        "right_ee_disp_mm": round(rd, 1),
                        "left_aperture_delta": round(la, 3),
                        "right_aperture_delta": round(ra, 3),
                    }
                    if self.grounder is not None and self.last_ground_queries:
                        try:
                            raw = self.grounder.query(self.last_ground_queries[:2], current_snap["images"])
                            decoded = decode_grounding_v22(raw, current_snap, self.last_ground_queries[:2])
                            obj_disp = {}
                            for q, info in decoded.items():
                                if "world_xyz_mm" in info and q in self.last_ground_world_mm:
                                    d = float(
                                        np.linalg.norm(
                                            np.asarray(info["world_xyz_mm"]) - np.asarray(self.last_ground_world_mm[q])
                                        )
                                    )
                                    obj_disp[q] = round(d, 1)
                                    self.last_ground_world_mm[q] = info["world_xyz_mm"]
                            if obj_disp:
                                vdelta["tracked_object_disp_mm"] = obj_disp
                        except Exception:
                            pass
                    receipts.append(
                        {"round": round_index, "tool": "verify", "status": "ok", "verify_delta": vdelta, "native_controls": 0}
                    )

                elif tool == "return_act":
                    held_arm = arm_is_holding_in_midair(self.env)
                    if held_arm is not None:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "return_act",
                                "status": "rejected_midair_handoff",
                                "error": (
                                    f"Cannot call return_act while {held_arm} arm is holding an object in mid-air. "
                                    "Finish placement with place_3d() first; return_act(mode='table_repaired') is ONLY allowed when all objects rest stably on the table."
                                ),
                                "native_controls": 0,
                            }
                        )
                        continue
                    return_spec = {"mode": "table_repaired"}
                    self.return_act_request = return_spec
                    receipts.append(
                        {"round": round_index, "tool": "return_act", "status": "ok", "handoff_spec": return_spec, "native_controls": 0}
                    )
                    break

            except TaskCompleted:
                completed = True
                if tool in PHYSICAL_ACTION_TOOLS_V22:
                    physical_actions_executed += 1
                receipts.append(
                    {
                        "round": round_index,
                        "tool": tool,
                        "status": "official_task_completed",
                        "native_controls": len(self.executor.actions) - controls_before,
                    }
                )
                break
            except (PlanningFailure, AssertionError, ValueError, RuntimeError) as exc:
                current_snap = public_observe_v22(self.env)
                receipts.append(
                    {
                        "round": round_index,
                        "tool": tool,
                        "status": "tool_error",
                        "error": str(exc)[:300],
                        "native_controls": len(self.executor.actions) - controls_before,
                    }
                )
                if self.env.take_action_cnt >= self.env.step_lim or len(self.executor.actions) >= self.executor.maximum_controls:
                    break

        if self.executor.actions:
            self.guard.recent_controls = self.executor.actions[-8:]

        ld_r, rd_r = _ee_displacement_mm(round_start_robot, current_snap["robot"])
        la_r, ra_r = _aperture_deltas(round_start_robot, current_snap["robot"])
        self.guard.record_round_outcome(
            calls,
            max_ee_disp_mm=max(ld_r, rd_r),
            max_aperture_delta=max(la_r, ra_r),
            executed_physical_actions=physical_actions_executed,
        )
        self.last_round_robot = current_snap["robot"]
        return receipts, current_snap, return_spec, completed
