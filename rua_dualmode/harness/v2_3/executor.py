"""Harness v2.3 Execution Engine: adds press_3d primitive, 1.8x zoom crops, and single-physical-action round refresh."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from rua_dualmode.harness.executor import MIN_SAFE_EE_Z_M, MIN_SAFE_TCP_Z_M, TCP_OFFSET_M, _aperture_deltas, _ee_displacement_mm, _quat_wxyz_to_rot, _rot_to_quat_wxyz, canonical_approach_rotation, public_observe_v21 as public_observe_v23
from rua_dualmode.harness.guards import LoopGuardStateV21
from rua_dualmode.harness.v2_2.executor import _budget_remaining, _safe_gripper_primitive_v22, execute_grasp_3d, execute_move_with_ik_fallback_v22, execute_place_3d
from rua_dualmode.harness.v2_2.handoff import arm_is_holding_in_midair
from rua_dualmode.harness.v2_3.ground import OpenVocabGrounderV23, decode_grounding_v23
from rua_dualmode.harness.v2_3.protocol import ARM_HOLDING_APERTURE_MAX, ARM_HOLDING_APERTURE_MIN, PHYSICAL_TOOLS_V23
from rua_dualmode.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted
from rua_dualmode.sim.robotwin.public_observation import robot_measurements


def execute_press_3d_v23(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    xyz_mm: list[float],
    *,
    press_depth_mm: float = 18.0,
    approach: str = "top",
) -> dict[str, Any]:
    """Precision press primitive for buttons, alarm clocks, switches, and staplers:
    close jaws -> pre-hover 55mm -> align 6mm pre-contact -> press through stroke -> 4 settle steps -> safe retract.
    """
    controls_before = len(executor.actions)
    before_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    tcp_m = np.asarray(xyz_mm, dtype=float) / 1000.0
    tcp_m[2] = max(tcp_m[2], MIN_SAFE_TCP_Z_M)

    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    app_dir = app_dir / max(1e-6, float(np.linalg.norm(app_dir)))

    # 1. Close gripper safely so closed fingertips act as a clean precision tip
    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 > 0.20 and not env.eval_success and _budget_remaining(executor) > 0:
        _safe_gripper_primitive_v22(env, executor, arm, "close")

    def _tcp_to_ee(pt_tcp: np.ndarray) -> np.ndarray:
        ee = pt_tcp - TCP_OFFSET_M * app_dir
        ee[2] = max(ee[2], MIN_SAFE_EE_Z_M)
        return ee

    # 2. Pre-hover 55 mm back along approach axis
    ee_hover = _tcp_to_ee(tcp_m - 0.055 * app_dir)
    hover_plan = execute_move_with_ik_fallback_v22(
        env, executor, arm, ee_hover, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir
    )
    q_use = hover_plan["target_pose"][3:]

    # 3. Precision align 6 mm before surface contact
    ee_align = _tcp_to_ee(tcp_m - 0.006 * app_dir)
    align_plan = execute_move_with_ik_fallback_v22(env, executor, arm, ee_align, q_use, approach_dir_world=app_dir)
    q_use = align_plan["target_pose"][3:]

    # 4. Press smoothly through travel stroke
    stroke_m = float(np.clip(press_depth_mm, 5.0, 60.0)) / 1000.0
    tcp_pressed = tcp_m + stroke_m * app_dir
    tcp_pressed[2] = max(tcp_pressed[2], MIN_SAFE_TCP_Z_M)
    ee_press = _tcp_to_ee(tcp_pressed)
    press_plan = execute_move_with_ik_fallback_v22(env, executor, arm, ee_press, q_use, approach_dir_world=app_dir)

    # Hold 4 settle controls at full press depth so button/switch latch registers cleanly
    if not env.eval_success and _budget_remaining(executor) > 0:
        cmd_hold = executor.held_robot_target()
        for _ in range(min(4, _budget_remaining(executor))):
            if env.eval_success:
                break
            executor.control(cmd_hold)

    # 5. Safe retract clear of button/switch
    if not env.eval_success and _budget_remaining(executor) >= 8:
        try:
            execute_move_with_ik_fallback_v22(
                env, executor, arm, ee_hover, press_plan["target_pose"][3:], approach_dir_world=-app_dir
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


def execute_nudge_3d_v23(
    env: Any,
    executor: NativeExecutor,
    arm: str,
    start_xyz_mm: list[float],
    delta_mm: list[float],
    *,
    approach: str = "top",
) -> dict[str, Any]:
    """Budget-safe fast v2.3 nudge_3d using _safe_gripper_primitive_v22 and fast v2.2 IK fallback."""
    controls_before = len(executor.actions)
    before_ee = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) * 1000.0
    tcp_start_m = np.asarray(start_xyz_mm, dtype=float) / 1000.0
    tcp_start_m[2] = max(tcp_start_m[2], MIN_SAFE_TCP_Z_M)
    delta_m = np.asarray(delta_mm, dtype=float) / 1000.0

    rot_nom = canonical_approach_rotation(env, arm, approach=approach)
    app_dir = rot_nom.as_matrix()[:, 0]
    ee_start_m = tcp_start_m - TCP_OFFSET_M * app_dir
    ee_start_m[2] = max(ee_start_m[2], MIN_SAFE_EE_Z_M)
    ee_hover_m = ee_start_m + np.array([0.0, 0.0, 0.065])

    ap0 = float(robot_measurements(env.robot)["actual_gripper_normalized"][0 if arm == "left" else 1])
    if ap0 > 0.25 and not env.eval_success and _budget_remaining(executor) > 0:
        _safe_gripper_primitive_v22(env, executor, arm, "close")

    hover_plan = execute_move_with_ik_fallback_v22(
        env, executor, arm, ee_hover_m, _rot_to_quat_wxyz(rot_nom), approach_dir_world=app_dir
    )
    q_use = hover_plan["target_pose"][3:]
    start_plan = execute_move_with_ik_fallback_v22(env, executor, arm, ee_start_m, q_use, approach_dir_world=app_dir)
    q_use = start_plan["target_pose"][3:]

    ee_end_m = np.asarray(env.get_arm_pose(arm)[:3], dtype=float) + delta_m
    ee_end_m[2] = max(ee_end_m[2], MIN_SAFE_EE_Z_M)
    push_plan = execute_move_with_ik_fallback_v22(
        env, executor, arm, ee_end_m, q_use, approach_dir_world=delta_m if np.linalg.norm(delta_m) > 1e-4 else app_dir
    )

    if not env.eval_success and _budget_remaining(executor) >= 8:
        ee_now = np.asarray(env.get_arm_pose(arm)[:3], dtype=float)
        try:
            execute_move_with_ik_fallback_v22(
                env, executor, arm, ee_now + np.array([0.0, 0.0, 0.065]), push_plan["target_pose"][3:]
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


class GenericToolExecutorV23:
    """Harness v2.3 executor: single world-changing physical action per round + 1.8x zoom crops + press_3d."""

    def __init__(
        self,
        env: Any,
        executor: NativeExecutor,
        guard: LoopGuardStateV21,
        grounder: OpenVocabGrounderV23 | None = None,
        init_qpos: np.ndarray | None = None,
        entry_occupied_arms: dict[str, bool] | None = None,
    ) -> None:
        self.env = env
        self.executor = executor
        self.guard = guard
        self.grounder = grounder
        self.init_qpos = None if init_qpos is None else np.asarray(init_qpos, dtype=float).copy()
        self.entry_occupied_arms: dict[str, bool] = dict(entry_occupied_arms or {"left": False, "right": False})
        self.s2_moved_arms: set[str] = set()
        self.last_ground_queries: list[str] = []
        self.last_ground_world_mm: dict[str, list[float]] = {}
        self.last_zoom_crops: list[dict[str, Any]] = []
        self.last_round_robot: dict[str, Any] | None = None
        self.return_act_request: dict[str, Any] | None = None

    def execute_round(
        self,
        calls: list[dict[str, Any]],
        snapshot: dict[str, Any],
        round_index: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None, bool, list[dict[str, Any]]]:
        receipts: list[dict[str, Any]] = []
        dup_err = self.guard.check_duplicate_no_progress(calls)
        if dup_err is not None:
            receipts.append(
                {"round": round_index, "tool": "guard", "status": "rejected_duplicate", "error": dup_err, "native_controls": 0}
            )
            self.guard.record_round_outcome(
                calls, max_ee_disp_mm=0.0, max_aperture_delta=0.0, executed_physical_actions=0
            )
            return receipts, snapshot, None, False, []

        round_start_robot = snapshot["robot"]
        current_snap = snapshot
        return_spec: dict[str, Any] | None = None
        completed = False
        physical_actions_executed = 0
        new_zoom_crops: list[dict[str, Any]] = []

        for call in calls:
            tool = call["tool"]
            controls_before = len(self.executor.actions)
            try:
                if tool == "observe":
                    current_snap = public_observe_v23(self.env)
                    receipts.append({"round": round_index, "tool": "observe", "status": "ok", "native_controls": 0})

                elif tool == "ground":
                    if self.grounder is None:
                        raise RuntimeError("SAM3 v2.3 grounder is not attached")
                    queries = call["queries"]
                    raw = self.grounder.query(queries, current_snap["images"])
                    decoded, zcrops = decode_grounding_v23(raw, current_snap, queries, max_zoom_crops=2)
                    self.last_ground_queries = list(queries)
                    if zcrops:
                        self.last_zoom_crops = zcrops
                        new_zoom_crops = zcrops
                    for q, info in decoded.items():
                        insts = info.get("instances") or []
                        if insts and "world_xyz_mm" in insts[0]:
                            self.last_ground_world_mm[q] = insts[0]["world_xyz_mm"]
                    receipts.append(
                        {
                            "round": round_index,
                            "tool": "ground",
                            "status": "ok",
                            "targets": decoded,
                            "zoom_crop_count": len(zcrops),
                            "native_controls": 0,
                        }
                    )

                elif tool == "press_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if ARM_HOLDING_APERTURE_MIN < ap_cur < ARM_HOLDING_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "press_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm is already holding an object (aperture={ap_cur:.3f}); do NOT call press_3d on {arm}. Use place_3d({arm}, dest_xyz_mm), move_to, the other arm, or return_act.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_press_3d_v23(
                        self.env,
                        self.executor,
                        arm,
                        call["xyz_mm"],
                        press_depth_mm=float(call.get("press_depth_mm", 18.0)),
                        approach=str(call.get("approach", "top")),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
                    receipts.append({"round": round_index, "tool": "press_3d", **res})
                    break  # Single physical action ends round to refresh live observation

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
                    plan = execute_move_with_ik_fallback_v22(
                        self.env, self.executor, arm, target_xyz_m, target_quat
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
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
                    break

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
                    plan = execute_move_with_ik_fallback_v22(
                        self.env, self.executor, arm, np.asarray(xyz_mm, dtype=float) / 1000.0, target_quat
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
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
                    break

                elif tool == "gripper":
                    arm = call["arm"]
                    state = call["state"]
                    ap_before = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if (
                        state == "open"
                        and (ARM_HOLDING_APERTURE_MIN < ap_before < ARM_HOLDING_APERTURE_MAX)
                        and (arm not in self.s2_moved_arms)
                    ):
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "gripper",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_before:.3f}); refusing blind open before moving/placing. Use place_3d({arm}, dest_xyz_mm), move_to, or return_act.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    err = self.guard.check_redundant_gripper(arm, state, current_snap["robot"])
                    if err is not None:
                        receipts.append(
                            {"round": round_index, "tool": "gripper", "arm": arm, "status": "rejected_redundant_gripper", "error": err, "native_controls": 0}
                        )
                        continue
                    _safe_gripper_primitive_v22(self.env, self.executor, arm, state)
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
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
                    break

                elif tool == "grasp_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if ARM_HOLDING_APERTURE_MIN < ap_cur < ARM_HOLDING_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "grasp_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm is already holding an object (aperture={ap_cur:.3f}); do NOT call grasp_3d on {arm} (would open jaws and drop it). Use place_3d({arm}, dest_xyz_mm), move_to, the other arm, or return_act.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_grasp_3d(
                        self.env,
                        self.executor,
                        arm,
                        call["xyz_mm"],
                        approach=call.get("approach", "top"),
                        rpy_deg=call.get("rpy_deg"),
                        lift_mm=float(call.get("lift_mm", 60.0)),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
                    receipts.append({"round": round_index, "tool": "grasp_3d", **res})
                    break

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
                    current_snap = public_observe_v23(self.env)
                    receipts.append({"round": round_index, "tool": "place_3d", **res})
                    break

                elif tool == "nudge_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if ARM_HOLDING_APERTURE_MIN < ap_cur < ARM_HOLDING_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "nudge_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm is already holding an object (aperture={ap_cur:.3f}); do NOT call nudge_3d on {arm}. Use place_3d({arm}, dest_xyz_mm), move_to, the other arm, or return_act.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_nudge_3d_v23(
                        self.env,
                        self.executor,
                        arm,
                        call["start_xyz_mm"],
                        call["delta_mm"],
                        approach=call.get("approach", "top"),
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe_v23(self.env)
                    receipts.append({"round": round_index, "tool": "nudge_3d", **res})
                    break

                elif tool == "verify":
                    current_snap = public_observe_v23(self.env)
                    ref_robot = self.last_round_robot or round_start_robot
                    ld, rd = _ee_displacement_mm(ref_robot, current_snap["robot"])
                    la, ra = _aperture_deltas(ref_robot, current_snap["robot"])
                    vdelta: dict[str, Any] = {
                        "left_ee_disp_mm": round(ld, 1),
                        "right_ee_disp_mm": round(rd, 1),
                        "left_aperture_delta": round(la, 3),
                        "right_aperture_delta": round(ra, 3),
                    }
                    receipts.append(
                        {"round": round_index, "tool": "verify", "status": "ok", "verify_delta": vdelta, "native_controls": 0}
                    )

                elif tool == "return_act":
                    hmode = str(call.get("handoff_mode") or "table_repaired")
                    if hmode == "direct_keep":
                        return_spec = {"mode": "direct_keep"}
                        self.return_act_request = return_spec
                        receipts.append(
                            {"round": round_index, "tool": "return_act", "status": "ok", "handoff_spec": return_spec, "native_controls": 0}
                        )
                        break
                    held_arm = arm_is_holding_in_midair(self.env)
                    if held_arm is not None and not self.entry_occupied_arms.get(held_arm, False):
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "return_act",
                                "status": "rejected_midair_handoff",
                                "error": f"Cannot call return_act while {held_arm} arm holds an object grasped in S2; use place_3d() first.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    if held_arm is not None and self.entry_occupied_arms.get(held_arm, False):
                        hmode = "keep_grasp_direct"
                    return_spec = {"mode": hmode}
                    if hmode == "pregrasp_stage":
                        if call.get("arm"):
                            return_spec["arm"] = call["arm"]
                        if call.get("xyz_mm"):
                            return_spec["xyz_mm"] = call["xyz_mm"]
                        elif self.last_ground_world_mm:
                            return_spec["xyz_mm"] = next(iter(self.last_ground_world_mm.values()))
                        if call.get("approach"):
                            return_spec["approach"] = call["approach"]
                    self.return_act_request = return_spec
                    receipts.append(
                        {"round": round_index, "tool": "return_act", "status": "ok", "handoff_spec": return_spec, "native_controls": 0}
                    )
                    break

            except TaskCompleted:
                completed = True
                if tool in PHYSICAL_TOOLS_V23:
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
                current_snap = public_observe_v23(self.env)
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
        return receipts, current_snap, return_spec, completed, new_zoom_crops
