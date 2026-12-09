"""Fermata harness Execution Engine: fuses Mechanisms 1-4 inside a single unified round executor.

- Mechanism 1: Dynamically tracks calibrated est_table_z_m and metric depth for every primitive.
- Mechanism 2: Injects Turn-0 [PRE-GROUNDED 3D SCENE] before the first VLM decision.
- Mechanism 3: Closed-loop grasp_3d empty-air self-check retry, batched IK neighborhood search,
  Occupied-Arm Guard + non-holding idle-arm gripper hygiene, and 0-perturbation direct_keep.
- Mechanism 4: Closed-loop step_vla(steps) sub-tool running frozen Official 140K inside System 2.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from fermata.harness.robotwin.embodiment import ALOHA_ROBOTWIN, EmbodimentConfig, URDFSphereFK, get_urdf_fk
from fermata.harness.robotwin.ground import SharedPerceptionClient, decode_grounding
from fermata.harness.robotwin.protocol import PHYSICAL_TOOLS
from fermata.harness.robotwin.step_vla import execute_step_vla
from fermata.harness.robotwin.tool_bank import (
    OCCUPIED_APERTURE_MAX,
    OCCUPIED_APERTURE_MIN,
    RegionCache,
    dynamic_safety_floors,
    execute_grasp_3d,
    execute_inspect_wrist,
    execute_move,
    execute_nudge_3d,
    execute_place_3d,
    execute_press_3d,
)
from fermata.harness.executor import (
    _aperture_deltas,
    _ee_displacement_mm,
    _quat_wxyz_to_rot,
    _rot_to_quat_wxyz,
    public_observe_core,
)
from fermata.sim.robotwin.public_observation import robot_measurements


def public_observe(env: Any) -> dict[str, Any]:
    """Public observation wrapper adding exact actual_qpos_14 for 0.000mm URDFSphereFK calibration."""
    snap = public_observe_core(env)
    meas = robot_measurements(env.robot)
    snap["robot"]["actual_qpos_14"] = np.asarray(meas["actual_joint_vector"], dtype=float).round(6).tolist()
    return snap
from fermata.harness.guards import LoopGuardStateCore
from fermata.harness.ext.executor import _safe_gripper_primitive_ext
from fermata.harness.robotwin.tool_bank import arm_is_holding_in_midair as arm_is_holding_in_midair
from fermata.sim.robotwin.native_executor import NativeExecutor, PlanningFailure, TaskCompleted


PLACE_EMPTY_APERTURE_LOW = 0.195
PLACE_EMPTY_APERTURE_HIGH = 0.95


class GenericToolExecutor:
    """Fermata harness single-physical-action round executor."""

    def __init__(
        self,
        env: Any,
        executor: NativeExecutor,
        guard: LoopGuardStateCore,
        *,
        perception: SharedPerceptionClient | Any | None = None,
        vla_act_fn: Callable[[dict[str, np.ndarray], str], np.ndarray] | None = None,
        instruction: str = "",
        init_qpos: np.ndarray | None = None,
        entry_occupied_arms: dict[str, bool] | None = None,
        est_table_z_m: float | None = None,
        cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
        fk: URDFSphereFK | None = None,
    ) -> None:
        self.env = env
        self.executor = executor
        self.guard = guard
        self.perception = perception
        self.vla_act_fn = vla_act_fn
        self.instruction = str(instruction)
        self.init_qpos = None if init_qpos is None else np.asarray(init_qpos, dtype=float).copy()
        self.entry_occupied_arms: dict[str, bool] = dict(entry_occupied_arms or {"left": False, "right": False})
        self.cfg = cfg
        self.fk = fk if fk is not None else get_urdf_fk(cfg)
        self.est_table_z_m: float = float(cfg.nominal_table_z_m if est_table_z_m is None else est_table_z_m)
        self.region_cache = RegionCache(voxel_m=0.10)

        self.s2_moved_arms: set[str] = set()
        self.last_ground_queries: list[str] = []
        self.last_ground_world_mm: dict[str, list[float]] = {}
        self.last_ground_instances: list[dict[str, Any]] = []
        self.last_zoom_crops: list[dict[str, Any]] = []
        self.last_depth_calib: dict[str, Any] | None = None
        self.last_round_robot: dict[str, Any] | None = None
        self.return_act_request: dict[str, Any] | None = None
        self.grasp_retries_attempted: int = 0
        self.grasp_retries_recovered: int = 0

    def update_table_height(self, depth_calib: dict[str, Any] | None) -> None:
        if depth_calib and depth_calib.get("ok") and depth_calib.get("est_table_z_m") is not None:
            self.est_table_z_m = float(depth_calib["est_table_z_m"])
            self.last_depth_calib = depth_calib

    def seed_known_objects(self, objs: list[dict[str, Any]] | None) -> None:
        if not objs:
            return
        seeded: list[dict[str, Any]] = []
        for o in objs:
            xyz = o.get("xyz_mm") or o.get("world_xyz_mm")
            if xyz is not None and len(xyz) == 3:
                seeded.append(
                    {
                        "xyz_mm": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
                        "top_z_mm": float(o["top_z_mm"]) if o.get("top_z_mm") is not None else float(xyz[2]),
                    }
                )
        if seeded:
            self.last_ground_instances = seeded

    def check_press_3d_target(
        self,
        arm: str,
        xyz_mm: list[float],
        approach: str,
        robot_state: dict[str, Any],
    ) -> str | None:
        """Generic guard rejecting mid-air press_3d calls targeting own hovering gripper or empty space above objects."""
        px, py, pz = float(xyz_mm[0]), float(xyz_mm[1]), float(xyz_mm[2])
        est_tz_mm = round(self.est_table_z_m * 1000.0, 1)
        pt = np.asarray([px, py, pz], dtype=float)

        for ref_k in (f"{arm}_tcp_xyz_mm", f"{arm}_ee_xyz_mm"):
            ref_v = robot_state.get(ref_k)
            if ref_v is not None and len(ref_v) == 3:
                dist_self = float(np.linalg.norm(pt - np.asarray(ref_v, dtype=float)))
                if pz > est_tz_mm + 45.0 and dist_self < 38.0:
                    return (
                        f"press_3d xyz_mm={xyz_mm} matches {arm} arm's current mid-air position "
                        f"({dist_self:.1f}mm away, z={pz:.1f}mm); pass the target object's tabletop/top_z_mm "
                        f"coordinates or use move('{arm}', [0,0,-150])."
                    )

        nearby_top_zs: list[float] = []
        for o in self.last_ground_instances:
            oxyz = o.get("xyz_mm") or o.get("world_xyz_mm")
            if oxyz is None or len(oxyz) != 3:
                continue
            if float(np.hypot(px - float(oxyz[0]), py - float(oxyz[1]))) <= 110.0:
                nearby_top_zs.append(float(o.get("top_z_mm") if o.get("top_z_mm") is not None else oxyz[2]))

        if nearby_top_zs:
            max_press_z = max(max(nearby_top_zs) + 38.0, est_tz_mm + 65.0)
        else:
            max_press_z = est_tz_mm + (120.0 if str(approach) == "top" else 140.0)

        if pz > max_press_z:
            return (
                f"press_3d z={pz:.1f}mm is floating in mid-air above target surface ceiling "
                f"({max_press_z:.1f}mm, est_table_z_mm={est_tz_mm:.1f}mm); use target top_z_mm, "
                f"call ground(queries), or use move('{arm}', [0,0,-150])."
            )
        return None

    def check_place_3d_arm_holding(self, arm: str, robot_state: dict[str, Any]) -> str | None:
        """Generic Empty-Arm Guard: reject place_3d when the named arm is clearly empty (closed fist or wide open)."""
        ap_cur = float(robot_state.get(f"{arm}_gripper_aperture", 1.0))
        if ap_cur <= PLACE_EMPTY_APERTURE_LOW or ap_cur >= PLACE_EMPTY_APERTURE_HIGH:
            other = "right" if arm == "left" else "left"
            ap_other = float(robot_state.get(f"{other}_gripper_aperture", 1.0))
            other_hint = (
                f" (note: {other} arm IS holding an object with aperture={ap_other:.3f} — use '{other}' if placing that object!)"
                if (OCCUPIED_APERTURE_MIN < ap_other < PLACE_EMPTY_APERTURE_HIGH)
                else ""
            )
            return (
                f"{arm} arm is empty (aperture={ap_cur:.3f}) and holds NO object to place{other_hint}; "
                f"call grasp_3d('{arm}', xyz_mm) to pick first, or use move/step_vla/return_act."
            )
        return None

    def execute_round(
        self,
        calls: list[dict[str, Any]],
        snapshot: dict[str, Any],
        round_index: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any] | None, bool, list[dict[str, Any]]]:
        receipts: list[dict[str, Any]] = []
        dup_err = self.guard.check_duplicate_no_progress(calls)
        if dup_err is not None:
            hint_msg = (
                f"{dup_err} Do NOT repeat the same call; execute press_3d/grasp_3d/place_3d/nudge_3d/step_vla/move "
                "or return_act('table_repaired') now."
            )
            receipts.append(
                {"round": round_index, "tool": "guard", "status": "rejected_duplicate", "error": hint_msg, "native_controls": 0}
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
        _, min_ee_z = dynamic_safety_floors(self.est_table_z_m, cfg=self.cfg)

        for call in calls:
            tool = call["tool"]
            controls_before = len(self.executor.actions)
            try:
                if tool == "observe":
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "observe", "status": "ok", "native_controls": 0})

                elif tool == "ground":
                    if self.perception is None:
                        raise RuntimeError("Fermata harness perception client is not attached")
                    queries = call["queries"]
                    raw = self.perception.perceive(queries, current_snap["images"], need_depth=True)
                    decoded, zcrops, dcal = decode_grounding(
                        raw, current_snap, queries, fk=self.fk, cfg=self.cfg, max_zoom_crops=2
                    )
                    self.update_table_height(dcal)
                    self.last_ground_queries = list(queries)
                    if zcrops:
                        self.last_zoom_crops = zcrops
                        new_zoom_crops = zcrops
                    new_insts: list[dict[str, Any]] = []
                    for q, info in decoded.items():
                        insts = info.get("instances") or []
                        if insts and "world_xyz_mm" in insts[0]:
                            self.last_ground_world_mm[q] = insts[0]["world_xyz_mm"]
                        for inst in insts:
                            if inst.get("world_xyz_mm") is not None:
                                new_insts.append(
                                    {
                                        "xyz_mm": inst["world_xyz_mm"],
                                        "top_z_mm": inst.get("top_z_mm", inst["world_xyz_mm"][2]),
                                    }
                                )
                    if new_insts:
                        self.last_ground_instances = new_insts
                    receipts.append(
                        {
                            "round": round_index,
                            "tool": "ground",
                            "status": "ok",
                            "est_table_z_mm": round(self.est_table_z_m * 1000.0, 1),
                            "targets": decoded,
                            "zoom_crop_count": len(zcrops),
                            "native_controls": 0,
                        }
                    )

                elif tool == "inspect_wrist":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if OCCUPIED_APERTURE_MIN < ap_cur < OCCUPIED_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "inspect_wrist",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_cur:.3f}); use the free arm for inspect_wrist.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_inspect_wrist(
                        self.env,
                        self.executor,
                        arm,
                        call["xyz_mm"],
                        est_table_z_m=self.est_table_z_m,
                        region_cache=self.region_cache,
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "inspect_wrist", **res})
                    break

                elif tool == "step_vla":
                    if self.vla_act_fn is None:
                        raise RuntimeError("step_vla callback is not attached")
                    res = execute_step_vla(
                        self.env,
                        self.executor,
                        self.vla_act_fn,
                        self.instruction,
                        steps=int(call.get("steps", 80)),
                        init_qpos=self.init_qpos,
                        clean_idle_before=True,
                    )
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "step_vla", **res})
                    break

                elif tool == "press_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if 0.215 < ap_cur < OCCUPIED_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "press_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_cur:.3f}); do NOT call press_3d on {arm}.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    app_p = str(call.get("approach", "top"))
                    midair_err = self.check_press_3d_target(arm, call["xyz_mm"], app_p, current_snap["robot"])
                    if midair_err is not None:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "press_3d",
                                "arm": arm,
                                "status": "rejected_midair_press",
                                "error": midair_err,
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_press_3d(
                        self.env,
                        self.executor,
                        arm,
                        call["xyz_mm"],
                        press_depth_mm=float(call.get("press_depth_mm", 18.0)),
                        approach=str(call.get("approach", "top")),
                        est_table_z_m=self.est_table_z_m,
                        region_cache=self.region_cache,
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "press_3d", **res})
                    break

                elif tool == "grasp_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if OCCUPIED_APERTURE_MIN < ap_cur < OCCUPIED_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "grasp_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_cur:.3f}); do NOT call grasp_3d on {arm}.",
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
                        est_table_z_m=self.est_table_z_m,
                        region_cache=self.region_cache,
                        enable_self_check_retry=True,
                    )
                    if res.get("retry_attempted"):
                        self.grasp_retries_attempted += 1
                    if res.get("retry_recovered"):
                        self.grasp_retries_recovered += 1
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "grasp_3d", **res})
                    break

                elif tool == "place_3d":
                    arm = call["arm"]
                    place_err = self.check_place_3d_arm_holding(arm, current_snap["robot"])
                    if place_err is not None:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "place_3d",
                                "arm": arm,
                                "status": "rejected_empty_arm_place",
                                "error": place_err,
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_place_3d(
                        self.env,
                        self.executor,
                        arm,
                        call["dest_xyz_mm"],
                        clearance_mm=float(call.get("clearance_mm", 120.0)),
                        approach=call.get("approach", "top"),
                        release=bool(call.get("release", True)),
                        est_table_z_m=self.est_table_z_m,
                        region_cache=self.region_cache,
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "place_3d", **res})
                    break

                elif tool == "nudge_3d":
                    arm = call["arm"]
                    ap_cur = float(current_snap["robot"][f"{arm}_gripper_aperture"])
                    if 0.215 < ap_cur < OCCUPIED_APERTURE_MAX:
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "nudge_3d",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_cur:.3f}); do NOT call nudge_3d on {arm}.",
                                "native_controls": 0,
                            }
                        )
                        continue
                    res = execute_nudge_3d(
                        self.env,
                        self.executor,
                        arm,
                        call["start_xyz_mm"],
                        call["delta_mm"],
                        approach=call.get("approach", "top"),
                        est_table_z_m=self.est_table_z_m,
                        region_cache=self.region_cache,
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
                    receipts.append({"round": round_index, "tool": "nudge_3d", **res})
                    break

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
                    target_xyz_m[2] = max(target_xyz_m[2], min_ee_z)
                    if np.linalg.norm(rot_deg) > 1e-3:
                        delta_r = Rotation.from_rotvec(rot_deg, degrees=True)
                        target_quat = _rot_to_quat_wxyz(delta_r * _quat_wxyz_to_rot(curr_pose[3:]))
                    else:
                        target_quat = curr_pose[3:]
                    plan = execute_move(
                        self.env, self.executor, arm, target_xyz_m, target_quat, region_cache=self.region_cache
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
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
                    target_xyz_m = np.asarray(xyz_mm, dtype=float) / 1000.0
                    target_xyz_m[2] = max(target_xyz_m[2], min_ee_z)
                    if rpy_deg is not None:
                        target_quat = _rot_to_quat_wxyz(Rotation.from_euler("xyz", rpy_deg, degrees=True))
                    else:
                        target_quat = curr_pose[3:]
                    plan = execute_move(
                        self.env, self.executor, arm, target_xyz_m, target_quat, region_cache=self.region_cache
                    )
                    self.s2_moved_arms.add(arm)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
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
                        and (OCCUPIED_APERTURE_MIN < ap_before < OCCUPIED_APERTURE_MAX)
                        and (arm not in self.s2_moved_arms)
                    ):
                        receipts.append(
                            {
                                "round": round_index,
                                "tool": "gripper",
                                "arm": arm,
                                "status": "rejected_occupied_arm_guard",
                                "error": f"{arm} arm holds an object (aperture={ap_before:.3f}); refusing blind open before moving/placing.",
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
                    _safe_gripper_primitive_ext(self.env, self.executor, arm, state)
                    physical_actions_executed += 1
                    current_snap = public_observe(self.env)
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

                elif tool == "verify":
                    current_snap = public_observe(self.env)
                    ref_robot = self.last_round_robot or round_start_robot
                    ld, rd = _ee_displacement_mm(ref_robot, current_snap["robot"])
                    la, ra = _aperture_deltas(ref_robot, current_snap["robot"])
                    vdelta = {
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
                                "error": f"Cannot call return_act while {held_arm} arm holds an object grasped in S2; use place_3d() or step_vla() first.",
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
                if tool in PHYSICAL_TOOLS:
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
                current_snap = public_observe(self.env)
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


__all__ = [
    "GenericToolExecutor",
    "public_observe",
]
