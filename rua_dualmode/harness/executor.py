"""Harness v2.1 execution engine: Multi-Candidate IK Fallback + grasp_3d / nudge_3d + v2.1 tool dispatch.

Strictly public-observation compliant: reads ONLY public RGB, camera projections, and robot proprioception.
All physical controls flow through NativeExecutor so env.take_action_cnt accounting is exact.
"""

from __future__ import annotations

from time import perf_counter
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rua_dualmode.sim.robotwin.feedback_visual import triangulate
from rua_dualmode.harness.ground import CAMERAS, OpenVocabGrounderV21, decode_grounding_v21
from rua_dualmode.harness.guards import LoopGuardStateV21, PHYSICAL_ACTION_TOOLS
from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import camera_projection, robot_measurements
from rua_dualmode.sim.robotwin.return_reentry import camera_rgb

TCP_OFFSET_M = 0.12
MIN_SAFE_EE_Z_M = 0.765
MIN_SAFE_TCP_Z_M = 0.745


def public_observe_v21(env: Any) -> dict[str, Any]:
    """Read ONLY public RGB, calibrated camera projections, and robot proprioception."""
    tick = perf_counter()
    obs = env.get_obs()
    images = camera_rgb(obs)
    native_images = {c: obs["observation"][c]["rgb"] for c in CAMERAS}
    projections = {c: camera_projection(obs["observation"][c], images[c]) for c in CAMERAS}

    meas = robot_measurements(env.robot)
    left_pose = np.asarray(env.get_arm_pose("left"), dtype=float)
    right_pose = np.asarray(env.get_arm_pose("right"), dtype=float)
    left_tcp = np.asarray(env.robot.get_left_tcp_pose(), dtype=float)
    right_tcp = np.asarray(env.robot.get_right_tcp_pose(), dtype=float)
    left_rpy = Rotation.from_quat(left_pose[[4, 5, 6, 3]]).as_euler("xyz", degrees=True)
    right_rpy = Rotation.from_quat(right_pose[[4, 5, 6, 3]]).as_euler("xyz", degrees=True)
    cmd = np.asarray(meas["commanded_joint_vector"], dtype=float)
    ap = np.asarray(meas["actual_gripper_normalized"], dtype=float)

    robot = {
        "qpos_14": np.asarray(obs["joint_action"]["vector"], dtype=float).round(5).tolist(),
        "left_ee_xyz_mm": (left_pose[:3] * 1000.0).round(1).tolist(),
        "left_tcp_xyz_mm": (left_tcp[:3] * 1000.0).round(1).tolist(),
        "left_ee_quat_wxyz": left_pose[3:].round(5).tolist(),
        "left_ee_rpy_deg": left_rpy.round(1).tolist(),
        "left_gripper_aperture": round(float(ap[0]), 4),
        "left_gripper_commanded": round(float(cmd[6]), 4),
        "right_ee_xyz_mm": (right_pose[:3] * 1000.0).round(1).tolist(),
        "right_tcp_xyz_mm": (right_tcp[:3] * 1000.0).round(1).tolist(),
        "right_ee_quat_wxyz": right_pose[3:].round(5).tolist(),
        "right_ee_rpy_deg": right_rpy.round(1).tolist(),
        "right_gripper_aperture": round(float(ap[1]), 4),
        "right_gripper_commanded": round(float(cmd[13]), 4),
    }
    return {
        "counter": int(env.take_action_cnt),
        "images": images,
        "native_images": native_images,
        "projection": projections,
        "robot": robot,
        "raw_obs": obs,
        "observation_seconds": round(perf_counter() - tick, 4),
    }


def _quat_wxyz_to_rot(q_wxyz: np.ndarray) -> Rotation:
    q = np.asarray(q_wxyz, dtype=float)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]])


def _rot_to_quat_wxyz(rot: Rotation) -> np.ndarray:
    q_xyzw = rot.as_quat()
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def canonical_approach_rotation(env: Any, arm: str, approach: str = "top", rpy_deg: list[float] | None = None) -> Rotation:
    """Build ALOHA-Agilex EE rotation where local +X points along the grasp approach direction.

    At home pose, local +X = world +Y (forward), local +Y = world -X, local +Z = world +Z (up).
    - approach='top': pitch +90 deg around local Y so local +X points straight down (world -Z).
    - approach='front': pitch +15 deg around local Y so local +X points forward & slightly down.
    """
    if rpy_deg is not None:
        return Rotation.from_euler("xyz", rpy_deg, degrees=True)
    orig_pose = np.asarray(
        env.robot.left_original_pose if arm == "left" else env.robot.right_original_pose,
        dtype=float,
    )
    r_home = _quat_wxyz_to_rot(orig_pose[3:])
    if approach == "top":
        return r_home * Rotation.from_euler("y", 90.0, degrees=True)
    if approach == "front":
        return r_home * Rotation.from_euler("y", 15.0, degrees=True)
    raise ValueError(f"Unsupported approach {approach!r}; expected 'top' or 'front'")


def _build_ik_candidates(
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    curr_quat_wxyz: np.ndarray | None = None,
    approach_dir_world: np.ndarray | None = None,
) -> list[tuple[str, int, np.ndarray]]:
    """Generate prioritized (label, tier, pose7_wxyz) fallback candidates around a target pose.

    Tiers preserve exact target position first (tier 0: 180 deg gripper symmetry + pitch/yaw tweaks),
    then backoff 10mm (tier 1) and 20mm (tier 2) along -approach_dir_world, then small Z clearance (tier 3).
    """
    xyz = np.asarray(target_xyz_m, dtype=float)
    r_base = _quat_wxyz_to_rot(target_quat_wxyz)
    if approach_dir_world is None:
        app = r_base.as_matrix()[:, 0]  # local +X is gripper approach axis
    else:
        app = np.asarray(approach_dir_world, dtype=float)
    norm_app = float(np.linalg.norm(app))
    app = app / norm_app if norm_app > 1e-6 else np.array([0.0, 0.0, -1.0])

    # Local orientation perturbations: symmetry flips (180 deg around gripper X & local Z) + +/-15, +/-30 deg.
    ori_variants: list[tuple[str, Rotation]] = [
        ("flip_z180", r_base * Rotation.from_euler("z", 180.0, degrees=True)),
        ("flip_x180", r_base * Rotation.from_euler("x", 180.0, degrees=True)),
        ("pitch_p15", r_base * Rotation.from_euler("y", 15.0, degrees=True)),
        ("pitch_m15", r_base * Rotation.from_euler("y", -15.0, degrees=True)),
        ("yaw_p15", r_base * Rotation.from_euler("z", 15.0, degrees=True)),
        ("yaw_m15", r_base * Rotation.from_euler("z", -15.0, degrees=True)),
        ("pitch_p30", r_base * Rotation.from_euler("y", 30.0, degrees=True)),
        ("pitch_m30", r_base * Rotation.from_euler("y", -30.0, degrees=True)),
        ("yaw_p30", r_base * Rotation.from_euler("z", 30.0, degrees=True)),
        ("yaw_m30", r_base * Rotation.from_euler("z", -30.0, degrees=True)),
        ("flip_x180_pitch_p15", r_base * Rotation.from_euler("xy", [180.0, 15.0], degrees=True)),
        ("flip_x180_pitch_m15", r_base * Rotation.from_euler("xy", [180.0, -15.0], degrees=True)),
        ("flip_z180_pitch_p15", r_base * Rotation.from_euler("zy", [180.0, 15.0], degrees=True)),
        ("flip_z180_pitch_m15", r_base * Rotation.from_euler("zy", [180.0, -15.0], degrees=True)),
    ]
    if curr_quat_wxyz is not None:
        ori_variants.append(("keep_curr_ori", _quat_wxyz_to_rot(curr_quat_wxyz)))

    candidates: list[tuple[str, int, np.ndarray]] = []
    # Tier 0: Exact target xyz with symmetry/pitch/yaw variants
    for name, rot in ori_variants:
        candidates.append((f"exact_{name}", 0, np.concatenate([xyz, _rot_to_quat_wxyz(rot)])))

    # Tier 1 & 2: Backoff 10mm and 20mm along -approach_dir
    for tier, backoff_m in ((1, 0.010), (2, 0.020)):
        p_back = xyz - backoff_m * app
        tag = f"back{int(round(backoff_m * 1000))}mm"
        candidates.append((f"{tag}_orig", tier, np.concatenate([p_back, target_quat_wxyz])))
        for name, rot in ori_variants[:10]:
            candidates.append((f"{tag}_{name}", tier, np.concatenate([p_back, _rot_to_quat_wxyz(rot)])))

    # Tier 3: +15mm vertical lift clearance (escapes near-table collision/joint limits)
    p_lift = xyz + np.array([0.0, 0.0, 0.015])
    candidates.append(("lift15mm_orig", 3, np.concatenate([p_lift, target_quat_wxyz])))
    for name, rot in ori_variants[:6]:
        candidates.append((f"lift15mm_{name}", 3, np.concatenate([p_lift, _rot_to_quat_wxyz(rot)])))

    return candidates


def _trajectory_joint_length(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())


def _plan_single(env: Any, arm: str, pose7: np.ndarray) -> dict[str, Any]:
    plan_fn = getattr(env.robot, f"{arm}_plan_path")
    return plan_fn(pose7.tolist())


def _plan_batch_safe(env: Any, arm: str, poses7: list[np.ndarray]) -> list[dict[str, Any]]:
    """Try GPU batch planning via robot.<arm>_plan_multi_path; fall back cleanly to sequential plan_path."""
    multi_fn = getattr(env.robot, f"{arm}_plan_multi_path", None)
    if multi_fn is not None and len(poses7) > 1:
        try:
            res = multi_fn([p.tolist() for p in poses7])
            statuses = res.get("status")
            positions = res.get("position")
            if statuses is not None and positions is not None and len(statuses) == len(poses7):
                out = []
                for i in range(len(poses7)):
                    st = str(statuses[i])
                    pos = np.asarray(positions[i]) if st == "Success" else None
                    out.append({"status": st, "position": pos})
                return out
        except Exception:
            pass
    return [_plan_single(env, arm, p) for p in poses7]


def _execute_planned_positions(
    executor: NativeExecutor,
    arm: str,
    positions: np.ndarray,
) -> int:
    """Execute a 6-DOF planned trajectory through NativeExecutor.control() with exact step accounting."""
    positions = np.asarray(positions, dtype=float)
    assert positions.ndim == 2 and positions.shape[1] == 6 and len(positions) > 0
    indices = list(range(executor.stride, len(positions), executor.stride))
    if not indices or indices[-1] != len(positions) - 1:
        indices.append(len(positions) - 1)
    before = len(executor.actions)
    target = executor.held_robot_target()
    sl = slice(0, 6) if arm == "left" else slice(7, 13)
    for idx in indices:
        target[sl] = positions[idx]
        executor.control(target)
        if executor.env.eval_success:
            break
    return len(executor.actions) - before


def plan_with_ik_fallback(
    env: Any,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
    batch_chunk_size: int = 16,
) -> dict[str, Any]:
    """Plan exact pose first; on failure search multi-candidate fallback and return shortest-path winner."""
    tick = perf_counter()
    target_xyz_m = np.asarray(target_xyz_m, dtype=float)
    target_quat_wxyz = np.asarray(target_quat_wxyz, dtype=float)
    exact_pose = np.concatenate([target_xyz_m, target_quat_wxyz])

    plan0 = _plan_single(env, arm, exact_pose)
    if plan0.get("status") == "Success" and len(plan0.get("position", [])) > 0:
        pos0 = np.asarray(plan0["position"], dtype=float)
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

    curr_pose = np.asarray(env.get_arm_pose(arm), dtype=float)
    candidates = _build_ik_candidates(
        target_xyz_m,
        target_quat_wxyz,
        curr_quat_wxyz=curr_pose[3:],
        approach_dir_world=approach_dir_world,
    )

    # Evaluate tier-by-tier so we don't pay extra latency once a low-tier exact-position rescue succeeds.
    tried = 1
    succeeded_total = 0
    best: tuple[tuple[int, float], str, int, np.ndarray, np.ndarray] | None = None
    tiers = sorted({t for _, t, _ in candidates})
    for tier in tiers:
        tier_cands = [c for c in candidates if c[1] == tier]
        tier_hits = []
        for start in range(0, len(tier_cands), batch_chunk_size):
            chunk = tier_cands[start : start + batch_chunk_size]
            results = _plan_batch_safe(env, arm, [c[2] for c in chunk])
            tried += len(chunk)
            for (label, t_id, pose7), res in zip(chunk, results):
                if res.get("status") == "Success" and res.get("position") is not None and len(res["position"]) > 0:
                    pos = np.asarray(res["position"], dtype=float)
                    if pos.ndim == 2 and pos.shape[1] == 6:
                        plen = _trajectory_joint_length(pos)
                        succeeded_total += 1
                        tier_hits.append(((t_id, plen), label, t_id, pose7, pos))
        if tier_hits:
            tier_hits.sort(key=lambda item: item[0])
            best = tier_hits[0]
            break

    if best is None:
        return {
            "success": False,
            "fallback_used": True,
            "candidate_label": "none",
            "tier": -1,
            "target_pose": exact_pose,
            "positions": None,
            "path_len_rad": None,
            "candidates_tried": tried,
            "candidates_succeeded": 0,
            "planning_seconds": round(perf_counter() - tick, 4),
        }

    (_, plen), label, t_id, pose7, pos = best
    return {
        "success": True,
        "fallback_used": True,
        "candidate_label": label,
        "tier": t_id,
        "target_pose": pose7,
        "positions": pos,
        "path_len_rad": round(plen, 4),
        "candidates_tried": tried,
        "candidates_succeeded": succeeded_total,
        "planning_seconds": round(perf_counter() - tick, 4),
    }


def execute_move_with_ik_fallback(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    target_xyz_m: np.ndarray,
    target_quat_wxyz: np.ndarray,
    *,
    approach_dir_world: np.ndarray | None = None,
) -> dict[str, Any]:
    plan = plan_with_ik_fallback(
        env, arm, target_xyz_m, target_quat_wxyz, approach_dir_world=approach_dir_world
    )
    if not plan["success"]:
        raise PlanningFailure(f"{arm} plan status Fail (all {plan['candidates_tried']} IK candidates failed)")
    controls = _execute_planned_positions(executor, arm, plan["positions"])
    plan["native_controls"] = controls
    return plan


def _grasp_approach_candidates(
    env: Any,
    arm: str,
    tcp_target_m: np.ndarray,
    *,
    approach: str = "top",
    rpy_deg: list[float] | None = None,
) -> list[tuple[str, Rotation]]:
    """Build ordered grasp approach orientations with automatic 45-deg tilted-front & symmetry fallback."""
    orig_pose = np.asarray(
        env.robot.left_original_pose if arm == "left" else env.robot.right_original_pose,
        dtype=float,
    )
    r_home = _quat_wxyz_to_rot(orig_pose[3:])
    # Horizontal yaw angle from the arm's home base toward the target XY (clamped to +/-35 deg for natural wrist pose).
    dx = float(tcp_target_m[0] - orig_pose[0])
    dy = max(0.08, float(tcp_target_m[1] - orig_pose[1]))
    yaw_toward_deg = float(np.clip(-np.degrees(np.arctan2(dx, dy)), -35.0, 35.0))

    r_top = r_home * Rotation.from_euler("y", 90.0, degrees=True)
    r_front = r_home * Rotation.from_euler("y", 15.0, degrees=True)
    r_tilt45 = r_home * Rotation.from_euler("y", 45.0, degrees=True)
    r_tilt45_sym = r_tilt45 * Rotation.from_euler("x", 180.0, degrees=True)
    r_tilt45_yaw = r_home * Rotation.from_euler("zy", [yaw_toward_deg, 45.0], degrees=True)
    r_tilt45_yaw_sym = r_tilt45_yaw * Rotation.from_euler("x", 180.0, degrees=True)
    r_front25_yaw = r_home * Rotation.from_euler("zy", [yaw_toward_deg, 25.0], degrees=True)

    cands: list[tuple[str, Rotation]] = []
    if rpy_deg is not None:
        cands.append(("custom_rpy", Rotation.from_euler("xyz", rpy_deg, degrees=True)))
    if approach == "top":
        cands.extend(
            [
                ("top", r_top),
                ("tilted_front_45", r_tilt45),
                ("tilted_front_45_yaw", r_tilt45_yaw),
                ("tilted_front_45_sym", r_tilt45_sym),
                ("tilted_front_45_yaw_sym", r_tilt45_yaw_sym),
                ("front_25_yaw", r_front25_yaw),
            ]
        )
    elif approach == "front":
        cands.extend(
            [
                ("front", r_front),
                ("tilted_front_45", r_tilt45),
                ("tilted_front_45_yaw", r_tilt45_yaw),
                ("tilted_front_45_sym", r_tilt45_sym),
                ("top", r_top),
            ]
        )
    else:
        raise ValueError(f"Unsupported approach {approach!r}; expected 'top' or 'front'")
    return cands


def _arm_reach_hint(arm: str, tcp_target_m: np.ndarray) -> str:
    other = "right" if arm == "left" else "left"
    x_mm, y_mm = float(tcp_target_m[0] * 1000.0), float(tcp_target_m[1] * 1000.0)
    if (arm == "left" and x_mm > 60.0) or (arm == "right" and x_mm < -60.0):
        return f"Target x={x_mm:.0f}mm is on the {other} side; prefer arm='{other}'."
    if y_mm > 260.0:
        return (
            f"Target y={y_mm:.0f}mm is near deep workspace reach limit for {arm} arm; "
            f"consider nudging closer or using arm='{other}' if closer."
        )
    return f"Consider adjusting target height/offset or switching to arm='{other}'."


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
) -> dict[str, Any]:
    """Composite 3D grasp primitive with automatic 45-deg tilted-front & symmetry IK fallback."""
    controls_before = len(executor.actions)
    tcp_target_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    tcp_target_m[2] = max(tcp_target_m[2], MIN_SAFE_TCP_Z_M)

    # 1. Open gripper if needed
    meas0 = robot_measurements(env.robot)
    ap0 = float(meas0["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 < 0.75:
        executor.primitive(env.open_gripper(arm))

    # 2. Search ordered approach candidates (top -> tilted_front_45 -> tilted_front_45_yaw/sym -> front_25)
    #    Pre-plan pregrasp BEFORE executing physical motion so unreachable approaches spend 0 controls.
    approach_cands = _grasp_approach_candidates(env, arm, tcp_target_m, approach=approach, rpy_deg=rpy_deg)
    chosen_approach = None
    pre_plan = None
    descend_plan = None
    tried_approaches: list[str] = []

    for app_label, rot_nom in approach_cands:
        tried_approaches.append(app_label)
        app_dir = rot_nom.as_matrix()[:, 0]
        ee_target_m = tcp_target_m - TCP_OFFSET_M * app_dir
        ee_target_m[2] = max(ee_target_m[2], MIN_SAFE_EE_Z_M)

        is_angled = app_label != "top"
        pre_offset_m = (0.065 if is_angled else pregrasp_offset_mm / 1000.0)
        pregrasp_ee_m = ee_target_m - pre_offset_m * app_dir
        pregrasp_ee_m[2] = max(
            pregrasp_ee_m[2],
            ee_target_m[2] + (0.045 if is_angled else 0.0),
            MIN_SAFE_EE_Z_M + 0.035,
        )

        cand_pre = plan_with_ik_fallback(
            env, arm, pregrasp_ee_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir
        )
        if not cand_pre["success"]:
            continue

        # Execute verified pre-approach hover
        _execute_planned_positions(executor, arm, cand_pre["positions"])
        resolved_quat = cand_pre["target_pose"][3:]
        resolved_app = _quat_wxyz_to_rot(resolved_quat).as_matrix()[:, 0]

        # 3. Descend to grasp pose using resolved orientation (keep wrist consistent)
        grasp_ee_m = tcp_target_m - TCP_OFFSET_M * resolved_app
        grasp_ee_m[2] = max(grasp_ee_m[2], MIN_SAFE_EE_Z_M)
        cand_desc = plan_with_ik_fallback(
            env, arm, grasp_ee_m, resolved_quat, approach_dir_world=resolved_app
        )
        if cand_desc["success"]:
            _execute_planned_positions(executor, arm, cand_desc["positions"])
            chosen_approach = app_label
            pre_plan = cand_pre
            descend_plan = cand_desc
            break
        # If pregrasp succeeded but final descent failed, continue trying tilted/front fallbacks!

    if chosen_approach is None or pre_plan is None or descend_plan is None:
        hint = _arm_reach_hint(arm, tcp_target_m)
        raise PlanningFailure(
            f"{arm} grasp_3d failed across approaches {tried_approaches} at tcp_mm={np.round(tcp_target_m * 1000, 1).tolist()}. {hint}"
        )

    grasp_quat = descend_plan["target_pose"][3:]

    # 4. Close gripper & settle
    executor.primitive(env.close_gripper(arm))
    ap_after_close = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])

    # 5. Optional vertical lift & empty-grasp check
    lifted = False
    lift_fallback = False
    if lift_mm > 0.0 and not env.eval_success:
        curr_ee = np.asarray(env.get_arm_pose(arm), dtype=float)
        lift_target_m = curr_ee[:3] + np.array([0.0, 0.0, float(lift_mm) / 1000.0])
        try:
            lift_plan = execute_move_with_ik_fallback(
                env, executor, arm, lift_target_m, grasp_quat, approach_dir_world=np.array([0.0, 0.0, -1.0])
            )
            lifted = True
            lift_fallback = bool(lift_plan["fallback_used"])
        except PlanningFailure:
            lifted = False

    ap_after_lift = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    grasp_held_est = bool(0.035 <= ap_after_lift <= 0.90)
    return {
        "status": "ok",
        "arm": arm,
        "approach_requested": approach,
        "approach_used": chosen_approach,
        "approaches_tried": tried_approaches,
        "native_controls": len(executor.actions) - controls_before,
        "pregrasp_ik": pre_plan["candidate_label"],
        "descend_ik": descend_plan["candidate_label"],
        "lifted": lifted,
        "lift_ik_fallback": lift_fallback,
        "aperture_after_close": round(ap_after_close, 4),
        "aperture_after_lift": round(ap_after_lift, 4),
        "grasp_confirmed_nonzero_aperture": grasp_held_est,
    }


def execute_nudge_3d(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    start_xyz_mm: list[float],
    delta_mm: list[float],
    *,
    approach: str = "top",
) -> dict[str, Any]:
    """Composite 3D nudge/push primitive: close jaws -> hover -> touch start -> push delta -> retract up."""
    controls_before = len(executor.actions)
    tcp_start_m = np.asarray(start_xyz_mm, dtype=float) / 1000.0
    tcp_start_m[2] = max(tcp_start_m[2], MIN_SAFE_TCP_Z_M)
    delta_m = np.asarray(delta_mm, dtype=float) / 1000.0

    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    ee_start_m = tcp_start_m - TCP_OFFSET_M * app_dir
    ee_start_m[2] = max(ee_start_m[2], MIN_SAFE_EE_Z_M)
    ee_hover_m = ee_start_m + np.array([0.0, 0.0, 0.065])

    # 1. Close gripper so fingers form a clean pusher tip
    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 > 0.25:
        executor.primitive(env.close_gripper(arm))

    # 2. Hover above start contact point
    hover_plan = execute_move_with_ik_fallback(
        env, executor, arm, ee_hover_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir
    )
    q_use = hover_plan["target_pose"][3:]

    # 3. Lower to start contact point
    start_plan = execute_move_with_ik_fallback(env, executor, arm, ee_start_m, q_use, approach_dir_world=app_dir)
    q_use = start_plan["target_pose"][3:]

    # 4. Push along delta_m
    ee_end_m = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) + delta_m
    ee_end_m[2] = max(ee_end_m[2], MIN_SAFE_EE_Z_M)
    push_plan = execute_move_with_ik_fallback(
        env, executor, arm, ee_end_m, q_use, approach_dir_world=delta_m if np.linalg.norm(delta_m) > 1e-4 else app_dir
    )

    # 5. Retract upward cleanly
    if not env.eval_success:
        ee_now = np.asarray(env.get_arm_pose(arm)[:3], dtype=float)
        try:
            execute_move_with_ik_fallback(
                env, executor, arm, ee_now + np.array([0.0, 0.0, 0.065]), push_plan["target_pose"][3:]
            )
        except PlanningFailure:
            pass

    return {
        "status": "ok",
        "arm": arm,
        "native_controls": len(executor.actions) - controls_before,
        "hover_ik": hover_plan["candidate_label"],
        "start_ik": start_plan["candidate_label"],
        "push_ik": push_plan["candidate_label"],
    }


def _ee_displacement_mm(before_robot: dict[str, Any], after_robot: dict[str, Any]) -> tuple[float, float]:
    l_disp = float(
        np.linalg.norm(
            np.asarray(after_robot["left_ee_xyz_mm"], dtype=float)
            - np.asarray(before_robot["left_ee_xyz_mm"], dtype=float)
        )
    )
    r_disp = float(
        np.linalg.norm(
            np.asarray(after_robot["right_ee_xyz_mm"], dtype=float)
            - np.asarray(before_robot["right_ee_xyz_mm"], dtype=float)
        )
    )
    return l_disp, r_disp


def _aperture_deltas(before_robot: dict[str, Any], after_robot: dict[str, Any]) -> tuple[float, float]:
    dl = abs(float(after_robot["left_gripper_aperture"]) - float(before_robot["left_gripper_aperture"]))
    dr = abs(float(after_robot["right_gripper_aperture"]) - float(before_robot["right_gripper_aperture"]))
    return dl, dr


class GenericToolExecutorV21:
    """Executes Harness v2.1 calls via System 0 NativeExecutor without privileged data."""

    def __init__(
        self,
        env: Any,
        executor: NativeExecutor,
        guard: LoopGuardStateV21,
        grounder: OpenVocabGrounderV21 | None = None,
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
        """Execute 1..3 tool calls.

        Returns: (receipts, latest_snapshot, return_act_spec_or_None, task_completed)
        """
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
                    current_snap = public_observe_v21(self.env)
                    receipts.append({"round": round_index, "tool": "observe", "status": "ok", "native_controls": 0})

                elif tool == "ground":
                    if self.grounder is None:
                        raise RuntimeError("SAM3 v2.1 grounder is not attached")
                    queries = call["queries"]
                    raw = self.grounder.query(queries, current_snap["images"])
                    decoded = decode_grounding_v21(raw, current_snap, queries)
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
                    current_snap = public_observe_v21(self.env)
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
                    current_snap = public_observe_v21(self.env)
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
                    prim = self.env.open_gripper(arm) if state == "open" else self.env.close_gripper(arm)
                    self.executor.primitive(prim)
                    physical_actions_executed += 1
                    current_snap = public_observe_v21(self.env)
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
                    current_snap = public_observe_v21(self.env)
                    receipts.append({"round": round_index, "tool": "grasp_3d", **res})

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
                    current_snap = public_observe_v21(self.env)
                    receipts.append({"round": round_index, "tool": "nudge_3d", **res})

                elif tool == "verify":
                    current_snap = public_observe_v21(self.env)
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
                            decoded = decode_grounding_v21(raw, current_snap, self.last_ground_queries[:2])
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
                    return_spec = {
                        "mode": call.get("handoff_mode", "table_repaired"),
                        "active_arm": call.get("arm"),
                        "focus_xyz_mm": call.get("xyz_mm"),
                    }
                    self.return_act_request = return_spec
                    receipts.append(
                        {"round": round_index, "tool": "return_act", "status": "ok", "handoff_spec": return_spec, "native_controls": 0}
                    )
                    break

            except TaskCompleted:
                completed = True
                if tool in PHYSICAL_ACTION_TOOLS:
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
                current_snap = public_observe_v21(self.env)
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
