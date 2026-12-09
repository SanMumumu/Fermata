"""Mechanism 3: Shared Closed-Loop 4-Hook Universal Tool Bank (Fermata harness).

Four universal, task agnostic execution upgrades:
  1. Dynamic safety floor derived from calibrated est_table_z_m (fixes lowered-table air-grasp bug).
  2. Closed-loop grasp_3d aperture self-check: immediately checks post-close qpos aperture;
     if jaws closed on empty air (ap < 0.045), automatically re-opens and runs 1 local micro-offset retry
     without consuming an extra VLM turn.
  3. Batched cuRobo IK neighborhood tolerance search (14 prioritized cone/spatial candidates + 10 cm voxel RegionCache).
  4. Occupied-Arm Guard + mandatory non-holding idle-arm gripper hygiene (auto-open < 0.92 + 8 settle steps).
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from fermata.harness.robotwin.embodiment import ALOHA_ROBOTWIN, EmbodimentConfig
from fermata.harness.executor import (
    TCP_OFFSET_M,
    _arm_reach_hint,
    _grasp_approach_candidates,
    _plan_batch_safe,
    _plan_single,
    _quat_wxyz_to_rot,
    _rot_to_quat_wxyz,
    _trajectory_joint_length,
    canonical_approach_rotation,
)
from fermata.harness.ext.executor import (
    _budget_remaining,
    _execute_planned_positions_ext,
    _safe_gripper_primitive_ext,
    _trim_planned_positions_ext,
)
from fermata.harness.ext.handoff import _return_arm_home_ext
from fermata.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from fermata.sim.robotwin.public_observation import robot_measurements

OCCUPIED_APERTURE_MIN = 0.205
OCCUPIED_APERTURE_MAX = 0.88
EMPTY_GRASP_APERTURE_THRESH = 0.195
IDLE_OPEN_TARGET_THRESH = 0.92


def dynamic_safety_floors(
    est_table_z_m: float | None,
    *,
    cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
) -> tuple[float, float]:
    """Compute (min_safe_tcp_z_m, min_safe_ee_z_m) dynamically from calibrated tabletop height."""
    tz = float(cfg.nominal_table_z_m if est_table_z_m is None else est_table_z_m)
    min_tcp_z = float(np.clip(tz + 0.004, 0.604, 0.765))
    min_ee_z = float(np.clip(tz + 0.024, 0.624, 0.785))
    return min_tcp_z, min_ee_z


class RegionCache:
    """10 cm 3D voxel cache storing recently feasible IK orientations per arm."""

    def __init__(self, voxel_m: float = 0.10) -> None:
        self.voxel_m = float(voxel_m)
        self._cache: dict[tuple[str, int, int, int], np.ndarray] = {}

    def _key(self, arm: str, xyz_m: np.ndarray) -> tuple[str, int, int, int]:
        v = self.voxel_m
        return (arm, int(np.floor(xyz_m[0] / v)), int(np.floor(xyz_m[1] / v)), int(np.floor(xyz_m[2] / v)))

    def get(self, arm: str, xyz_m: np.ndarray) -> np.ndarray | None:
        return self._cache.get(self._key(arm, xyz_m))

    def put(self, arm: str, xyz_m: np.ndarray, quat_wxyz: np.ndarray) -> None:
        self._cache[self._key(arm, xyz_m)] = np.asarray(quat_wxyz, dtype=float).copy()


def plan_with_ik_neighborhood(
    env: Any,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    """Exact single-goal IK -> batched 14-candidate cone/spatial neighborhood search + RegionCache."""
    tick = perf_counter()
    xyz = np.asarray(target_xyz_m, dtype=float)
    q0 = np.asarray(target_quat_wxyz, dtype=float)
    exact_pose = np.concatenate([xyz, q0])

    plan0 = _plan_single(env, arm, exact_pose)
    if plan0.get("status") == "Success" and len(plan0.get("position", [])) > 0:
        pos0 = _trim_planned_positions_ext(np.asarray(plan0["position"], dtype=float))
        if region_cache is not None:
            region_cache.put(arm, xyz, q0)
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
    cached_q = region_cache.get(arm, xyz) if region_cache is not None else None

    p_back = xyz - 0.014 * app
    p_lift = xyz + np.array([0.0, 0.0, 0.015])
    # Lateral tangent vector perpendicular to approach axis for spatial micro-grid tolerance
    ref_ax = np.array([0.0, 0.0, 1.0]) if abs(app[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    lat = np.cross(app, ref_ax)
    lat = lat / max(1e-6, float(np.linalg.norm(lat)))
    p_lat_p = xyz + 0.012 * lat
    p_lat_m = xyz - 0.012 * lat

    q_fx180 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("x", 180.0, degrees=True))
    q_fz180 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", 180.0, degrees=True))
    q_pp18 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("y", 18.0, degrees=True))
    q_pm18 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("y", -18.0, degrees=True))
    q_yp20 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", 20.0, degrees=True))
    q_ym20 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("z", -20.0, degrees=True))
    q_rp15 = _rot_to_quat_wxyz(r_base * Rotation.from_euler("x", 15.0, degrees=True))

    # Fixed-size 14-candidate batch covering symmetry flips, cone rotations, cached orientation, & spatial grid
    cands: list[tuple[str, int, np.ndarray]] = [
        ("exact_flip_x180", 0, np.concatenate([xyz, q_fx180])),
        ("exact_flip_z180", 0, np.concatenate([xyz, q_fz180])),
        ("exact_pitch_p18", 0, np.concatenate([xyz, q_pp18])),
        ("exact_pitch_m18", 0, np.concatenate([xyz, q_pm18])),
        ("exact_yaw_p20", 0, np.concatenate([xyz, q_yp20])),
        ("exact_yaw_m20", 0, np.concatenate([xyz, q_ym20])),
        ("exact_roll_p15", 0, np.concatenate([xyz, q_rp15])),
        ("exact_cached_or_curr", 0, np.concatenate([xyz, cached_q if cached_q is not None else curr_pose[3:]])),
        ("back14mm_orig", 1, np.concatenate([p_back, q0])),
        ("back14mm_flip_x180", 1, np.concatenate([p_back, q_fx180])),
        ("lat_p12mm_orig", 1, np.concatenate([p_lat_p, q0])),
        ("lat_m12mm_orig", 1, np.concatenate([p_lat_m, q0])),
        ("lift15mm_orig", 2, np.concatenate([p_lift, q0])),
        ("lift15mm_curr_ori", 2, np.concatenate([p_lift, curr_pose[3:]])),
    ]

    results = _plan_batch_safe(env, arm, [c[2] for c in cands])
    hits = []
    for (label, tier, pose7), res in zip(cands, results):
        if res.get("status") == "Success" and res.get("position") is not None and len(res["position"]) > 0:
            pos = _trim_planned_positions_ext(np.asarray(res["position"], dtype=float))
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
            spos = _trim_planned_positions_ext(np.asarray(single_replan["position"], dtype=float))
            if spos.ndim == 2 and spos.shape[1] == 6 and len(spos) > 0:
                pos = spos
                plen = _trajectory_joint_length(pos)
    except Exception:
        pass
    if region_cache is not None:
        region_cache.put(arm, pose7[:3], pose7[3:])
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


def execute_move(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before motion")
    plan = plan_with_ik_neighborhood(
        env,
        arm,
        target_xyz_m,
        target_quat_wxyz,
        approach_dir_world=approach_dir_world,
        region_cache=region_cache,
    )
    if not plan["success"]:
        raise PlanningFailure(f"{arm} plan status Fail (all {plan['candidates_tried']} IK candidates failed)")
    controls = _execute_planned_positions_ext(executor, arm, plan["positions"])
    plan["native_controls"] = controls
    return plan


def execute_grasp_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    xyz_mm: list[float],
    *,
    approach: str = "top",
    rpy_deg: list[float] | None = None,
    lift_mm: float = 60.0,
    pregrasp_offset_mm: float = 80.0,
    est_table_z_m: float | None = None,
    region_cache: RegionCache | None = None,
    enable_self_check_retry: bool = True,
) -> dict[str, Any]:
    """Closed-loop 3D grasp primitive with dynamic table floor & 1-shot empty-air aperture self-check retry."""
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before grasp_3d")
    controls_before = len(executor.actions)
    min_tcp_z, min_ee_z = dynamic_safety_floors(est_table_z_m)

    tcp_target_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    tcp_target_m[2] = max(tcp_target_m[2], min_tcp_z)

    if (arm == "left" and tcp_target_m[0] > 0.24) or (arm == "right" and tcp_target_m[0] < -0.24):
        raise PlanningFailure(
            f"{arm} grasp_3d target xyz_mm={np.round(tcp_target_m * 1000, 1).tolist()} is laterally out of reach. "
            + _arm_reach_hint(arm, tcp_target_m)
        )

    arm_idx = 0 if arm == "left" else 1
    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][arm_idx])
    if ap0 < 0.78:
        _safe_gripper_primitive_ext(env, executor, arm, "open")

    approach_cands = _grasp_approach_candidates(env, arm, tcp_target_m, approach=approach, rpy_deg=rpy_deg)[:3]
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
        ee_grasp_m[2] = max(ee_grasp_m[2], min_ee_z)
        ee_pre_m = ee_grasp_m - pre_off_m * app_dir
        ee_pre_m[2] = max(ee_pre_m[2], min_ee_z + 0.04)

        cand_pre = plan_with_ik_neighborhood(
            env, arm, ee_pre_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir, region_cache=region_cache
        )
        if not cand_pre["success"]:
            continue
        _execute_planned_positions_ext(executor, arm, cand_pre["positions"])
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        resolved_quat = cand_pre["target_pose"][3:]
        resolved_app = _quat_wxyz_to_rot(resolved_quat).as_matrix()[:, 0]
        ee_grasp_aligned = tcp_target_m - TCP_OFFSET_M * resolved_app
        ee_grasp_aligned[2] = max(ee_grasp_aligned[2], min_ee_z)

        cand_grasp = plan_with_ik_neighborhood(
            env, arm, ee_grasp_aligned, resolved_quat, approach_dir_world=resolved_app, region_cache=region_cache
        )
        if cand_grasp["success"]:
            _execute_planned_positions_ext(executor, arm, cand_grasp["positions"])
            pre_plan = cand_pre
            grasp_plan = cand_grasp
            chosen_approach = app_label
            break

    if chosen_approach is None or pre_plan is None or grasp_plan is None:
        raise PlanningFailure(
            f"{arm} grasp_3d failed across approaches {tried_approaches} at xyz_mm={np.round(tcp_target_m * 1000, 1).tolist()}. "
            + _arm_reach_hint(arm, tcp_target_m)
        )

    _safe_gripper_primitive_ext(env, executor, arm, "close")
    ap_after_close = float(robot_measurements(env.robot)["actual_gripper_normalized"][arm_idx])

    # Hook 1: Closed-loop empty-air grasp self-check & 1-shot micro-offset retry (0 extra VLM turns!)
    retry_attempted = False
    retry_recovered = False
    if (
        enable_self_check_retry
        and ap_after_close < EMPTY_GRASP_APERTURE_THRESH
        and not env.eval_success
        and _budget_remaining(executor) >= 35
    ):
        retry_attempted = True
        try:
            _safe_gripper_primitive_ext(env, executor, arm, "open")
            g_quat = grasp_plan["target_pose"][3:]
            g_app = _quat_wxyz_to_rot(g_quat).as_matrix()[:, 0]
            # Step 10mm deeper along approach axis (respecting calibrated dynamic floor) + slight forward/down bias
            retry_tcp = tcp_target_m + 0.010 * g_app
            retry_tcp[2] = max(min(retry_tcp[2], tcp_target_m[2] - 0.008), min_tcp_z)
            # If already at floor, shift 10mm forward along +y (typical monocular head-view radial bias)
            if abs(retry_tcp[2] - tcp_target_m[2]) < 0.003:
                retry_tcp[1] = float(np.clip(tcp_target_m[1] + 0.012, -0.34, 0.34))
            ee_retry_pre = retry_tcp - TCP_OFFSET_M * g_app - 0.035 * g_app
            ee_retry_pre[2] = max(ee_retry_pre[2], min_ee_z + 0.02)
            ee_retry = retry_tcp - TCP_OFFSET_M * g_app
            ee_retry[2] = max(ee_retry[2], min_ee_z)

            p_rpre = plan_with_ik_neighborhood(env, arm, ee_retry_pre, g_quat, approach_dir_world=g_app, region_cache=region_cache)
            if p_rpre["success"] and _budget_remaining(executor) >= 20:
                _execute_planned_positions_ext(executor, arm, p_rpre["positions"])
                p_rgrasp = plan_with_ik_neighborhood(
                    env, arm, ee_retry, p_rpre["target_pose"][3:], approach_dir_world=g_app, region_cache=region_cache
                )
                if p_rgrasp["success"] and _budget_remaining(executor) >= 10:
                    _execute_planned_positions_ext(executor, arm, p_rgrasp["positions"])
                    grasp_plan = p_rgrasp
                    _safe_gripper_primitive_ext(env, executor, arm, "close")
                    ap_after_close = float(robot_measurements(env.robot)["actual_gripper_normalized"][arm_idx])
                    retry_recovered = bool(ap_after_close >= EMPTY_GRASP_APERTURE_THRESH)
        except (PlanningFailure, AssertionError):
            pass

    lifted = False
    lift_m = float(np.clip(lift_mm, 0.0, 180.0)) / 1000.0
    if lift_m >= 0.015 and not env.eval_success and _budget_remaining(executor) > 0:
        ee_now = np.asarray(env.get_arm_pose(arm), dtype=float)
        ee_lift_m = ee_now[:3] + np.array([0.0, 0.0, lift_m])
        try:
            execute_move(
                env,
                executor,
                arm,
                ee_lift_m,
                grasp_plan["target_pose"][3:],
                approach_dir_world=np.array([0.0, 0.0, -1.0]),
                region_cache=region_cache,
            )
            lifted = True
        except PlanningFailure:
            lifted = False

    ap_after_lift = float(robot_measurements(env.robot)["actual_gripper_normalized"][arm_idx])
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
        "retry_attempted": retry_attempted,
        "retry_recovered": retry_recovered,
        "grasp_confirmed_nonzero_aperture": bool(0.05 < ap_after_lift < 0.90),
        "native_controls": len(executor.actions) - controls_before,
    }


def execute_press_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    xyz_mm: list[float],
    *,
    press_depth_mm: float = 18.0,
    approach: str = "top",
    est_table_z_m: float | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    """Dynamic-floor precision press primitive."""
    controls_before = len(executor.actions)
    min_tcp_z, min_ee_z = dynamic_safety_floors(est_table_z_m)
    before_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    tcp_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    tcp_m[2] = max(tcp_m[2], min_tcp_z)

    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    app_dir = app_dir / max(1e-6, float(np.linalg.norm(app_dir)))

    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 > 0.20 and not env.eval_success and _budget_remaining(executor) > 0:
        _safe_gripper_primitive_ext(env, executor, arm, "close")

    def _tcp_to_ee(pt_tcp: np.ndarray) -> np.ndarray:
        ee = pt_tcp - TCP_OFFSET_M * app_dir
        ee[2] = max(ee[2], min_ee_z)
        return ee

    ee_hover = _tcp_to_ee(tcp_m - 0.055 * app_dir)
    hover_plan = execute_move(
        env, executor, arm, ee_hover, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir, region_cache=region_cache
    )
    q_use = hover_plan["target_pose"][3:]

    ee_align = _tcp_to_ee(tcp_m - 0.006 * app_dir)
    align_plan = execute_move(env, executor, arm, ee_align, q_use, approach_dir_world=app_dir, region_cache=region_cache)
    q_use = align_plan["target_pose"][3:]

    stroke_m = float(np.clip(press_depth_mm, 5.0, 60.0)) / 1000.0
    tcp_pressed = tcp_m + stroke_m * app_dir
    tcp_pressed[2] = max(tcp_pressed[2], min_tcp_z)
    ee_press = _tcp_to_ee(tcp_pressed)
    press_plan = execute_move(env, executor, arm, ee_press, q_use, approach_dir_world=app_dir, region_cache=region_cache)

    if not env.eval_success and _budget_remaining(executor) > 0:
        cmd_hold = executor.held_robot_target()
        for _ in range(min(4, _budget_remaining(executor))):
            if env.eval_success:
                break
            executor.control(cmd_hold)

    if not env.eval_success and _budget_remaining(executor) >= 8:
        try:
            execute_move(
                env, executor, arm, ee_hover, press_plan["target_pose"][3:], approach_dir_world=-app_dir, region_cache=region_cache
            )
        except (PlanningFailure, AssertionError):
            pass

    after_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    return {
        "status": "ok",
        "arm": arm,
        "approach_used": approach,
        "press_depth_mm": round(float(press_depth_mm), 1),
        "ee_disp_mm": round(float(np.linalg.norm(after_ee - before_ee)), 1),
        "native_controls": len(executor.actions) - controls_before,
        "hover_ik": hover_plan["candidate_label"],
        "press_ik": press_plan["candidate_label"],
    }


def execute_place_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    dest_xyz_mm: list[float],
    *,
    clearance_mm: float = 120.0,
    approach: str = "top",
    release: bool = True,
    est_table_z_m: float | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    """Dynamic-floor safe lift -> transit -> descend -> open -> retract primitive."""
    if _budget_remaining(executor) <= 0:
        raise PlanningFailure("Native control budget exhausted before place_3d")
    controls_before = len(executor.actions)
    min_tcp_z, min_ee_z = dynamic_safety_floors(est_table_z_m)
    before_ee = np.asarray(env.get_arm_pose(arm), dtype=float)

    dest_tcp_m = np.asarray(dest_xyz_mm, dtype=float) / 1000.0
    dest_tcp_m[2] = max(dest_tcp_m[2], min_tcp_z + 0.008)
    if (arm == "left" and dest_tcp_m[0] > 0.24) or (arm == "right" and dest_tcp_m[0] < -0.24):
        raise PlanningFailure(
            f"{arm} place_3d dest_xyz_mm={np.round(dest_tcp_m * 1000, 1).tolist()} is laterally out of reach. "
            + _arm_reach_hint(arm, dest_tcp_m)
        )

    clear_m = float(np.clip(clearance_mm, 50.0, 220.0)) / 1000.0
    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    q_curr = before_ee[3:]

    ee_dest_m = dest_tcp_m - TCP_OFFSET_M * app_dir
    ee_dest_m[2] = max(ee_dest_m[2], min_ee_z + 0.008)
    transit_z = max(float(before_ee[2]) + 0.05, float(ee_dest_m[2]) + clear_m, min_ee_z + 0.14)
    transit_z = min(transit_z, 1.18)

    # 1. Safe lift from current pose if below transit height
    q_use = q_curr
    if before_ee[2] < transit_z - 0.03 and not env.eval_success and _budget_remaining(executor) > 0:
        try:
            lift_p = execute_move(
                env, executor, arm, np.array([before_ee[0], before_ee[1], transit_z]), q_use, region_cache=region_cache
            )
            q_use = lift_p["target_pose"][3:]
        except PlanningFailure:
            pass

    # 2. Transit above destination
    ee_above_m = np.array([ee_dest_m[0], ee_dest_m[1], transit_z], dtype=float)
    above_plan = None
    for q_try in (_rot_to_quat_wxyz(rot_nom), q_use):
        if env.eval_success or _budget_remaining(executor) <= 0:
            break
        try:
            above_plan = execute_move(
                env, executor, arm, ee_above_m, q_try, approach_dir_world=app_dir, region_cache=region_cache
            )
            q_use = above_plan["target_pose"][3:]
            break
        except PlanningFailure:
            continue
    if above_plan is None and not env.eval_success:
        raise PlanningFailure(f"{arm} place_3d transit above {dest_xyz_mm} failed")

    # 3. Descend to placement target
    resolved_app = _quat_wxyz_to_rot(q_use).as_matrix()[:, 0]
    ee_place_m = dest_tcp_m - TCP_OFFSET_M * resolved_app
    ee_place_m[2] = max(ee_place_m[2], min_ee_z + 0.008)
    place_ik = "skipped"
    if not env.eval_success and _budget_remaining(executor) > 0:
        place_plan = execute_move(
            env, executor, arm, ee_place_m, q_use, approach_dir_world=resolved_app, region_cache=region_cache
        )
        place_ik = place_plan["candidate_label"]
        q_use = place_plan["target_pose"][3:]

    # 4. Open gripper + settle + retract clear
    released = False
    ap_after_rel = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if release and not env.eval_success and _budget_remaining(executor) > 0:
        _safe_gripper_primitive_ext(env, executor, arm, "open")
        cmd_open = executor.held_robot_target()
        cmd_open[6 if arm == "left" else 13] = 1.0
        for _ in range(min(6, _budget_remaining(executor))):
            if env.eval_success:
                break
            executor.control(cmd_open)
        released = True
        ap_after_rel = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])

    if not env.eval_success and _budget_remaining(executor) >= 10:
        try:
            ee_now = np.asarray(env.get_arm_pose(arm)[:3], dtype=float)
            execute_move(
                env,
                executor,
                arm,
                np.array([ee_now[0], ee_now[1], min(1.16, ee_now[2] + 0.08)]),
                q_use,
                region_cache=region_cache,
            )
        except (PlanningFailure, AssertionError):
            pass

    after_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    return {
        "status": "ok",
        "arm": arm,
        "approach_used": approach,
        "place_ik": place_ik,
        "released": released,
        "aperture_after_release": round(ap_after_rel, 4),
        "ee_disp_mm": round(float(np.linalg.norm(after_ee - before_ee[:3] * 1000.0)), 1),
        "native_controls": len(executor.actions) - controls_before,
    }


def execute_nudge_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    start_xyz_mm: list[float],
    delta_mm: list[float],
    *,
    approach: str = "top",
    est_table_z_m: float | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    """Dynamic-floor push/slide/open primitive."""
    controls_before = len(executor.actions)
    min_tcp_z, min_ee_z = dynamic_safety_floors(est_table_z_m)
    before_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    tcp_start_m = np.asarray(start_xyz_mm, dtype=float) / 1000.0
    tcp_start_m[2] = max(tcp_start_m[2], min_tcp_z)
    delta_m = np.asarray(delta_mm, dtype=float) / 1000.0

    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    ee_start_m = tcp_start_m - TCP_OFFSET_M * app_dir
    ee_start_m[2] = max(ee_start_m[2], min_ee_z)
    ee_hover_m = ee_start_m + np.array([0.0, 0.0, 0.065])

    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 > 0.25 and not env.eval_success and _budget_remaining(executor) > 0:
        _safe_gripper_primitive_ext(env, executor, arm, "close")

    hover_plan = execute_move(
        env, executor, arm, ee_hover_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir, region_cache=region_cache
    )
    q_use = hover_plan["target_pose"][3:]
    start_plan = execute_move(env, executor, arm, ee_start_m, q_use, approach_dir_world=app_dir, region_cache=region_cache)
    q_use = start_plan["target_pose"][3:]

    ee_end_m = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) + delta_m
    ee_end_m[2] = max(ee_end_m[2], min_ee_z)
    push_plan = execute_move(
        env,
        executor,
        arm,
        ee_end_m,
        q_use,
        approach_dir_world=delta_m if np.linalg.norm(delta_m) > 1e-4 else app_dir,
        region_cache=region_cache,
    )

    if not env.eval_success and _budget_remaining(executor) >= 8:
        ee_now = np.asarray(env.get_arm_pose(arm)[:3], dtype=float)
        try:
            execute_move(
                env,
                executor,
                arm,
                ee_now + np.array([0.0, 0.0, 0.065]),
                push_plan["target_pose"][3:],
                region_cache=region_cache,
            )
        except (PlanningFailure, AssertionError):
            pass

    after_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    return {
        "status": "ok",
        "arm": arm,
        "ee_disp_mm": round(float(np.linalg.norm(after_ee - before_ee)), 1),
        "native_controls": len(executor.actions) - controls_before,
        "hover_ik": hover_plan["candidate_label"],
        "start_ik": start_plan["candidate_label"],
        "push_ik": push_plan["candidate_label"],
    }


def execute_inspect_wrist(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    xyz_mm: list[float],
    *,
    est_table_z_m: float | None = None,
    region_cache: RegionCache | None = None,
) -> dict[str, Any]:
    """Position wrist camera ~140 mm above/back from target xyz_mm for close-up stereo inspection."""
    controls_before = len(executor.actions)
    _, min_ee_z = dynamic_safety_floors(est_table_z_m)
    before_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    target_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    rot_nom = canonical_approach_rotation(env, arm, approach="top")
    # Tilt slightly back (-25 deg) so wrist camera frames the target squarely
    rot_view = rot_nom * Rotation.from_euler("y", -25.0, degrees=True)
    ee_m = np.array(
        [
            float(np.clip(target_m[0], -0.45, 0.45)),
            float(np.clip(target_m[1] - 0.08, -0.36, 0.28)),
            float(np.clip(target_m[2] + 0.16, min_ee_z + 0.10, 1.15)),
        ],
        dtype=float,
    )
    plan = execute_move(env, executor, arm, ee_m, _rot_to_quat_wxyz(rot_view), region_cache=region_cache)
    after_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    return {
        "status": "ok",
        "arm": arm,
        "ik_candidate": plan["candidate_label"],
        "ee_disp_mm": round(float(np.linalg.norm(after_ee - before_ee)), 1),
        "native_controls": len(executor.actions) - controls_before,
    }


def occupied_arms_live(env: Any) -> dict[str, bool]:
    meas = robot_measurements(env.robot)
    aps = meas["actual_gripper_normalized"]
    return {
        "left": bool(OCCUPIED_APERTURE_MIN < float(aps[0]) < OCCUPIED_APERTURE_MAX),
        "right": bool(OCCUPIED_APERTURE_MIN < float(aps[1]) < OCCUPIED_APERTURE_MAX),
    }


def arm_is_holding_in_midair(env: Any) -> str | None:
    """Return arm name iff an arm holds an object (OCCUPIED_APERTURE_MIN < ap <= 0.85) lifted off the table (ee_z > 0.84)."""
    meas = robot_measurements(env.robot)
    for idx, arm in enumerate(("left", "right")):
        ap = float(meas["actual_gripper_normalized"][idx])
        cmd = float(meas["commanded_joint_vector"][6 if arm == "left" else 13])
        ee_z = float(env.get_arm_pose(arm)[2])
        if cmd < 0.25 and OCCUPIED_APERTURE_MIN < ap <= 0.85 and ee_z > 0.84:
            return arm
    return None


def clean_idle_arms_hygiene(
    env: Any,
    executor: NativeExecutor,
    *,
    init_qpos: np.ndarray | None = None,
    retract_encroaching: bool = False,
) -> dict[str, Any]:
    """Hook 3: Non-holding idle-arm gripper hygiene (forces closed/half-closed empty jaws open + 8 settle steps).

    Strictly preserves any arm currently holding an object (0.205 < ap < 0.88 or mid-air held).
    """
    before_c = len(executor.actions)
    held_arm = arm_is_holding_in_midair(env)
    occ_live = occupied_arms_live(env)
    cleaned: dict[str, Any] = {"held_arm": held_arm, "occupied_arms": occ_live, "actions": []}

    try:
        for idx, arm in enumerate(("left", "right")):
            if env.eval_success or _budget_remaining(executor) < 8:
                break
            if arm == held_arm or occ_live.get(arm, False):
                continue
            meas = robot_measurements(env.robot)
            ap = float(meas["actual_gripper_normalized"][idx])
            cmd_g = float(meas["commanded_joint_vector"][6 if arm == "left" else 13])
            if ap < IDLE_OPEN_TARGET_THRESH or cmd_g < IDLE_OPEN_TARGET_THRESH:
                _safe_gripper_primitive_ext(env, executor, arm, "open")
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
                    _return_arm_home_ext(env, executor, arm, init_qpos=init_qpos, open_gripper=True)
                    cleaned["actions"].append(f"retracted_encroaching_{arm}")
    except TaskCompleted:
        cleaned["completed_during_cleanup"] = True
    except (PlanningFailure, AssertionError) as exc:
        cleaned["cleanup_warning"] = str(exc)[:180]

    cleaned["completed_during_cleanup"] = bool(cleaned.get("completed_during_cleanup") or env.eval_success)
    cleaned["native_controls"] = len(executor.actions) - before_c
    return cleaned


__all__ = [
    "EMPTY_GRASP_APERTURE_THRESH",
    "IDLE_OPEN_TARGET_THRESH",
    "OCCUPIED_APERTURE_MAX",
    "OCCUPIED_APERTURE_MIN",
    "RegionCache",
    "arm_is_holding_in_midair",
    "clean_idle_arms_hygiene",
    "dynamic_safety_floors",
    "execute_grasp_3d",
    "execute_inspect_wrist",
    "execute_move",
    "execute_nudge_3d",
    "execute_place_3d",
    "execute_press_3d",
    "occupied_arms_live",
    "plan_with_ik_neighborhood",
]
