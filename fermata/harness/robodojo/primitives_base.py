"""Fault-tolerant Dual ARX-X5 IK primitives executor for RoboDojo LiteHarness.

Converts high-level tool calls (grasp_3d, place_3d, press_3d, move_to, gripper, recover_home, return_act)
into smooth 25 Hz 14D joint trajectories `[left_arm(6), left_ee(1), right_arm(6), right_ee(1)]` with
Occupied-Arm Guard, joint-limit / WristTable safety checks, and per-step dual-modality recording hooks.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy.spatial.transform import Rotation

from fermata.harness.robodojo.arx_kinematics import (
    DEFAULT_HOME_ARM_QPOS,
    DualARXKinematics,
    GRIPPER_CLOSE_VAL,
    GRIPPER_OPEN_VAL,
)
from fermata.harness.robodojo.compute_sandbox import run_compute_sandbox
from fermata.harness.robodojo.grounder import RoboDojoGrounder
from fermata.harness.robodojo.protocol_base import detect_occupied_arms


def pack_qpos14_from_obs(raw_obs: dict[str, Any]) -> np.ndarray:
    st = raw_obs.get("state") or raw_obs
    if "qpos_14d" in st:
        return np.asarray(st["qpos_14d"], dtype=np.float32).reshape(14)
    keys = ("left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state")
    return np.concatenate([np.asarray(st[k], dtype=np.float32).reshape(-1) for k in keys]).astype(np.float32)


def extract_robot_state_dict(kin: DualARXKinematics, qpos14: np.ndarray) -> dict[str, Any]:
    q = np.asarray(qpos14, dtype=float).reshape(14)
    l_xyz, _ = kin.tcp_pose_world("left", q[:6])
    r_xyz, _ = kin.tcp_pose_world("right", q[7:13])
    return {
        "qpos_14d": q.tolist(),
        "left_tcp_xyz_mm": [round(float(v) * 1000.0, 1) for v in l_xyz],
        "right_tcp_xyz_mm": [round(float(v) * 1000.0, 1) for v in r_xyz],
        "left_gripper": round(float(q[6]), 3),
        "right_gripper": round(float(q[13]), 3),
        "ee_pose_14d": np.concatenate([kin.link6_pose_wxyz("left", q[:6]), kin.link6_pose_wxyz("right", q[7:13])]).tolist(),
    }


class RoboDojoPrimitiveExecutor:
    """Executes LiteHarness tool calls against any RoboDojo step callback."""

    def __init__(
        self,
        kinematics: DualARXKinematics,
        step_fn: Callable[[np.ndarray, str], tuple[dict[str, Any], bool, bool, float]],
        get_obs_fn: Callable[[], dict[str, Any]],
        *,
        grounder: RoboDojoGrounder | None = None,
        home_qpos14: np.ndarray | None = None,
    ) -> None:
        self.kin = kinematics
        self.step_fn = step_fn  # (action14, primitive_tag) -> (raw_obs, done, success, score)
        self.get_obs_fn = get_obs_fn
        self.grounder = grounder
        if home_qpos14 is not None:
            self.home_qpos14 = np.asarray(home_qpos14, dtype=float).reshape(14).copy()
        else:
            self.home_qpos14 = np.concatenate(
                [DEFAULT_HOME_ARM_QPOS, [GRIPPER_OPEN_VAL], DEFAULT_HOME_ARM_QPOS, [GRIPPER_OPEN_VAL]]
            )
        self._last_verify_state: dict[str, Any] | None = None

    def _current_q14(self) -> np.ndarray:
        return pack_qpos14_from_obs(self.get_obs_fn()).astype(float)

    def _run_trajectory(self, traj14: np.ndarray, tag: str) -> tuple[int, bool, bool, float]:
        controls = 0
        done, succ, score = False, False, 0.0
        for act in traj14:
            _, done, succ, score = self.step_fn(np.asarray(act, dtype=np.float32).reshape(14), tag)
            controls += 1
            if done:
                break
        return controls, done, succ, score

    def _move_arm_q6(
        self,
        arm: str,
        target_q6: np.ndarray,
        *,
        gripper_val: float | None = None,
        tag: str = "move",
        max_vel: float = 1.25,
    ) -> tuple[int, bool, bool, float]:
        q_start = self._current_q14()
        q_goal = q_start.copy()
        if arm == "left":
            q_goal[:6] = target_q6
            if gripper_val is not None:
                q_goal[6] = float(gripper_val)
        else:
            q_goal[7:13] = target_q6
            if gripper_val is not None:
                q_goal[13] = float(gripper_val)
        # Bimanual AGP public-hull inter-arm clearance guard (blocks arm-vs-arm self-collision)
        if self.kin.bimanual_clearance_m(q_goal[:6], q_goal[7:13]) < 0.020:
            raise ValueError("bimanual_clearance_guard: target arm configuration violates 20mm inter-arm clearance")
        traj = self.kin.interpolate_joint_trajectory(q_start, q_goal, max_joint_vel_rad_s=max_vel)
        return self._run_trajectory(traj, tag)

    def _set_gripper(self, arm: str, state: str, *, hold_steps: int = 8, tag: str = "gripper") -> tuple[int, bool, bool, float]:
        q_cur = self._current_q14()
        target_val = GRIPPER_OPEN_VAL if state == "open" else GRIPPER_CLOSE_VAL
        q_goal = q_cur.copy()
        idx = 6 if arm == "left" else 13
        q_goal[idx] = target_val
        ramp = self.kin.interpolate_joint_trajectory(q_cur, q_goal, min_steps=4, max_steps=10)
        hold = np.repeat(q_goal[None, :], hold_steps, axis=0)
        return self._run_trajectory(np.vstack([ramp, hold]), tag)

    def _solve_with_fallback(
        self,
        arm: str,
        xyz_mm: list[float],
        *,
        approach: str = "top",
        yaw_deg: float | None = None,
        rpy_deg: list[float] | None = None,
        allow_surface_contact: bool = False,
        prefer_continuous: bool = False,
    ) -> dict[str, Any]:
        q14 = self._current_q14()
        q6 = q14[:6] if arm == "left" else q14[7:13]
        xyz_m = np.asarray(xyz_mm, dtype=float) / 1000.0
        # ARX-X5 physical finger tips (X5A.urdf joint7 x=86.57mm + link7.STL max_x=71.0mm = 157.6mm) extend
        # 12.6mm beyond TCP (gripper_bias=145.0mm). For top-down motions clamp TCP >= table_top_z + 14mm
        # (1.4mm fingertip clearance above tabletop) unless pressing (allow_surface_contact=True -> +4mm).
        if approach == "top" or rpy_deg is None:
            z_floor = self.kin.table_top_z + (0.004 if allow_surface_contact else 0.014)
        else:
            z_floor = self.kin.table_top_z + (0.002 if allow_surface_contact else 0.008)
        xyz_m[2] = max(xyz_m[2], z_floor)
        jj_w = 0.40 if prefer_continuous else 0.08

        if rpy_deg is not None:
            R_des = Rotation.from_euler("xyz", rpy_deg, degrees=True).as_matrix()
            candidates = [(R_des, 0.35), (R_des, 0.10), (self.kin.approach_rotation("top", yaw_deg), 0.15)]
        else:
            candidates = [
                (self.kin.approach_rotation(approach, yaw_deg), 0.35),
                (self.kin.approach_rotation("tilted" if approach == "top" else "top", yaw_deg), 0.20),
                (self.kin.approach_rotation(approach, yaw_deg), 0.05),
            ]
        best = None
        for R_c, ow in candidates:
            res = self.kin.solve_ik_tcp_world(arm, xyz_m, R_c, q_init=q6, ori_weight=ow, joint_jump_weight=jj_w)
            if best is None or res["pos_err_mm"] < best["pos_err_mm"]:
                best = res
            if res["ok"] and res["pos_err_mm"] <= 5.0:
                return res
        assert best is not None
        return best

    def execute_call(
        self,
        call: dict[str, Any],
        round_idx: int,
        cam_images: dict[str, np.ndarray],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], bool, bool, float]:
        """Execute one validated tool call. Returns (receipt, new_crops, req_return_act, done, score)."""
        tool = call["tool"]
        q_before = self._current_q14()
        rstate_before = extract_robot_state_dict(self.kin, q_before)
        occ = detect_occupied_arms(rstate_before)
        new_crops: list[dict[str, Any]] = []

        if tool == "observe":
            return ({"round": round_idx, "tool": "observe", "status": "ok", "controls": 0}, [], False, False, 0.0)

        if tool == "verify":
            cur = rstate_before
            delta = {}
            if self._last_verify_state is not None:
                l0 = np.asarray(self._last_verify_state["left_tcp_xyz_mm"])
                r0 = np.asarray(self._last_verify_state["right_tcp_xyz_mm"])
                delta = {
                    "left_ee_disp_mm": round(float(np.linalg.norm(np.asarray(cur["left_tcp_xyz_mm"]) - l0)), 1),
                    "right_ee_disp_mm": round(float(np.linalg.norm(np.asarray(cur["right_tcp_xyz_mm"]) - r0)), 1),
                    "left_gripper_delta": round(cur["left_gripper"] - self._last_verify_state["left_gripper"], 3),
                    "right_gripper_delta": round(cur["right_gripper"] - self._last_verify_state["right_gripper"], 3),
                }
            self._last_verify_state = cur
            return ({"round": round_idx, "tool": "verify", "status": "ok", "controls": 0, "result": delta}, [], False, False, 0.0)

        if tool == "compute":
            cres = run_compute_sandbox(call["code"])
            return (
                {
                    "round": round_idx,
                    "tool": "compute",
                    "status": cres["status"],
                    "controls": 0,
                    "result": cres.get("result"),
                    "error": cres.get("error"),
                },
                [],
                False,
                False,
                0.0,
            )

        if tool == "ground":
            if self.grounder is None:
                return (
                    {"round": round_idx, "tool": "ground", "status": "error", "controls": 0, "error": "grounder_unavailable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            targets, new_crops = self.grounder.ground(
                cam_images,
                call["queries"],
                qpos14=q_before,
                plane_z_mm=call.get("plane_z_mm"),
            )
            found = sum(t["count"] for t in targets.values())
            return (
                {
                    "round": round_idx,
                    "tool": "ground",
                    "status": "ok" if found > 0 else "empty",
                    "controls": 0,
                    "targets": targets,
                },
                new_crops,
                False,
                False,
                0.0,
            )

        if tool == "return_act":
            return (
                {
                    "round": round_idx,
                    "tool": "return_act",
                    "status": "ok",
                    "controls": 0,
                    "handoff_mode": call["handoff_mode"],
                    "burst_steps": call["burst_steps"],
                },
                [],
                True,
                False,
                0.0,
            )

        # ---- Physical IK primitives ----
        total_ctrl = 0
        done, succ, score = False, False, 0.0
        try:
            return self._execute_physical_primitive(
                tool=tool,
                call=call,
                round_idx=round_idx,
                rstate_before=rstate_before,
                occ=occ,
            )
        except ValueError as vexc:
            if "bimanual_clearance_guard" in str(vexc):
                return (
                    {
                        "round": round_idx,
                        "tool": tool,
                        "arm": call.get("arm"),
                        "status": "rejected",
                        "controls": total_ctrl,
                        "error": str(vexc),
                    },
                    [],
                    False,
                    done,
                    score,
                )
            raise

    def _execute_physical_primitive(
        self,
        *,
        tool: str,
        call: dict[str, Any],
        round_idx: int,
        rstate_before: dict[str, Any],
        occ: dict[str, bool],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], bool, bool, float]:
        total_ctrl = 0
        done, succ, score = False, False, 0.0

        if tool == "wait":
            n_steps = max(10, min(160, int(call.get("steps") or 40)))
            q_hold = self._current_q14()
            if occ["left"]:
                q_hold[6] = GRIPPER_CLOSE_VAL
            if occ["right"]:
                q_hold[13] = GRIPPER_CLOSE_VAL
            hold = np.repeat(q_hold[None, :], n_steps, axis=0)
            total_ctrl, done, succ, score = self._run_trajectory(hold, "wait")
            return (
                {"round": round_idx, "tool": "wait", "status": "ok", "controls": total_ctrl},
                [],
                False,
                done,
                score,
            )

        if tool == "recover_home":
            arms = call.get("arms", "both")
            open_g = bool(call.get("open_grippers", True))
            q_cur = self._current_q14()
            q_goal = q_cur.copy()
            if arms in ("left", "both"):
                q_goal[:6] = self.home_qpos14[:6]
                if open_g:
                    q_goal[6] = GRIPPER_OPEN_VAL
            if arms in ("right", "both"):
                q_goal[7:13] = self.home_qpos14[7:13]
                if open_g:
                    q_goal[13] = GRIPPER_OPEN_VAL
            traj = self.kin.interpolate_joint_trajectory(q_cur, q_goal, max_joint_vel_rad_s=1.4, min_steps=12, max_steps=60)
            hold = np.repeat(q_goal[None, :], 8, axis=0)
            total_ctrl, done, succ, score = self._run_trajectory(np.vstack([traj, hold]), "recover_home")
            return (
                {"round": round_idx, "tool": "recover_home", "arms": arms, "status": "ok", "controls": total_ctrl},
                [],
                False,
                done,
                score,
            )

        arm = call["arm"]
        if tool == "gripper":
            if call["state"] == "open" and occ[arm]:
                # Allow explicit open if intentional, but record it cleanly
                pass
            total_ctrl, done, succ, score = self._set_gripper(arm, call["state"], tag=f"gripper_{call['state']}")
            q_after = self._current_q14()
            g_after = round(float(q_after[6] if arm == "left" else q_after[13]), 3)
            return (
                {"round": round_idx, "tool": "gripper", "arm": arm, "status": "ok", "controls": total_ctrl, "gripper_after": g_after},
                [],
                False,
                done,
                score,
            )

        if tool in ("grasp_3d", "press_3d") and occ[arm]:
            return (
                {
                    "round": round_idx,
                    "tool": tool,
                    "arm": arm,
                    "status": "rejected",
                    "controls": 0,
                    "error": f"occupied_arm_guard: {arm} already holding an object; use place_3d, move_to, or other arm",
                },
                [],
                False,
                False,
                0.0,
            )

        if tool == "move_to":
            cur_xyz = list(rstate_before[f"{arm}_tcp_xyz_mm"])
            if "xyz_mm" in call:
                tgt = list(call["xyz_mm"])
            else:
                d = call["delta_mm"]
                if max(abs(x) for x in d) < 3.0:
                    return (
                        {"round": round_idx, "tool": "move_to", "arm": arm, "status": "rejected", "controls": 0, "error": "zero_or_negligible_motion"},
                        [],
                        False,
                        False,
                        0.0,
                    )
                tgt = [cur_xyz[i] + d[i] for i in range(3)]
            ik = self._solve_with_fallback(arm, tgt, rpy_deg=call.get("rpy_deg"), prefer_continuous=bool(occ[arm]))
            if not ik["ok"]:
                return (
                    {"round": round_idx, "tool": "move_to", "arm": arm, "status": "ik_failed", "controls": 0, "pos_err_mm": ik["pos_err_mm"], "error": "ik_unreachable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            hold_g = GRIPPER_CLOSE_VAL if occ[arm] else None
            total_ctrl, done, succ, score = self._move_arm_q6(arm, ik["q6"], gripper_val=hold_g, tag="move_to")
            q_after = self._current_q14()
            ee_after = np.asarray(extract_robot_state_dict(self.kin, q_after)[f"{arm}_tcp_xyz_mm"])
            disp = round(float(np.linalg.norm(ee_after - np.asarray(cur_xyz))), 1)
            return (
                {"round": round_idx, "tool": "move_to", "arm": arm, "status": "ok", "controls": total_ctrl, "pos_err_mm": ik["pos_err_mm"], "ee_disp_mm": disp},
                [],
                False,
                done,
                score,
            )

        if tool == "grasp_3d":
            tgt = list(call["xyz_mm"])
            app = call.get("approach", "top")
            yaw = call.get("yaw_deg")
            lift = float(call.get("lift_mm", 70.0))
            pre = [tgt[0], tgt[1], tgt[2] + 95.0] if app == "top" else [tgt[0], tgt[1] - 90.0, tgt[2] + 25.0]
            ik_pre = self._solve_with_fallback(arm, pre, approach=app, yaw_deg=yaw)
            ik_grasp = self._solve_with_fallback(arm, tgt, approach=app, yaw_deg=yaw)
            if not ik_pre["ok"] or not ik_grasp["ok"]:
                return (
                    {"round": round_idx, "tool": "grasp_3d", "arm": arm, "status": "ik_failed", "controls": 0, "pos_err_mm": max(ik_pre["pos_err_mm"], ik_grasp["pos_err_mm"]), "error": "grasp_ik_unreachable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            c1, done, succ, score = self._set_gripper(arm, "open", hold_steps=4, tag="grasp_open")
            total_ctrl += c1
            if not done:
                c2, done, succ, score = self._move_arm_q6(arm, ik_pre["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="grasp_pre")
                total_ctrl += c2
            if not done:
                c3, done, succ, score = self._move_arm_q6(arm, ik_grasp["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="grasp_contact", max_vel=0.85)
                total_ctrl += c3
            if not done:
                c4, done, succ, score = self._set_gripper(arm, "close", hold_steps=10, tag="grasp_close")
                total_ctrl += c4
            if not done and lift > 5.0:
                ik_lift = self._solve_with_fallback(arm, [tgt[0], tgt[1], tgt[2] + lift], approach=app, yaw_deg=yaw)
                if ik_lift["ok"]:
                    c5, done, succ, score = self._move_arm_q6(arm, ik_lift["q6"], gripper_val=GRIPPER_CLOSE_VAL, tag="grasp_lift")
                    total_ctrl += c5
            q_after = self._current_q14()
            g_after = round(float(q_after[6] if arm == "left" else q_after[13]), 3)
            return (
                {
                    "round": round_idx,
                    "tool": "grasp_3d",
                    "arm": arm,
                    "status": "ok",
                    "controls": total_ctrl,
                    "pos_err_mm": ik_grasp["pos_err_mm"],
                    "gripper_after": g_after,
                    "grasp_confirmed": bool(0.06 < g_after < 0.88),
                },
                [],
                False,
                done,
                score,
            )

        if tool == "place_3d":
            dest = list(call["dest_xyz_mm"])
            app = call.get("approach", "top")
            yaw = call.get("yaw_deg")
            clr = float(call.get("clearance_mm", 120.0))
            rel = bool(call.get("release", True))
            cur_xyz = list(rstate_before[f"{arm}_tcp_xyz_mm"])
            lift_z = max(cur_xyz[2] + 60.0, dest[2] + clr)
            ik_up = self._solve_with_fallback(arm, [cur_xyz[0], cur_xyz[1], lift_z], approach=app, yaw_deg=yaw, prefer_continuous=bool(occ[arm]))
            ik_above = self._solve_with_fallback(arm, [dest[0], dest[1], lift_z], approach=app, yaw_deg=yaw, prefer_continuous=bool(occ[arm]))
            ik_dest = self._solve_with_fallback(arm, dest, approach=app, yaw_deg=yaw, prefer_continuous=bool(occ[arm]))
            if not ik_dest["ok"]:
                return (
                    {"round": round_idx, "tool": "place_3d", "arm": arm, "status": "ik_failed", "controls": 0, "pos_err_mm": ik_dest["pos_err_mm"], "error": "place_ik_unreachable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            hold_g = GRIPPER_CLOSE_VAL if occ[arm] else None
            if ik_up["ok"]:
                c1, done, succ, score = self._move_arm_q6(arm, ik_up["q6"], gripper_val=hold_g, tag="place_lift")
                total_ctrl += c1
            if not done and ik_above["ok"]:
                c2, done, succ, score = self._move_arm_q6(arm, ik_above["q6"], gripper_val=hold_g, tag="place_transit")
                total_ctrl += c2
            if not done:
                c3, done, succ, score = self._move_arm_q6(arm, ik_dest["q6"], gripper_val=hold_g, tag="place_contact", max_vel=0.80)
                total_ctrl += c3
            if not done and rel:
                c4, done, succ, score = self._set_gripper(arm, "open", hold_steps=8, tag="place_release")
                total_ctrl += c4
                if not done and ik_above["ok"]:
                    c5, done, succ, score = self._move_arm_q6(arm, ik_above["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="place_retract")
                    total_ctrl += c5
            return (
                {
                    "round": round_idx,
                    "tool": "place_3d",
                    "arm": arm,
                    "status": "ok",
                    "controls": total_ctrl,
                    "pos_err_mm": ik_dest["pos_err_mm"],
                    "released": rel,
                },
                [],
                False,
                done,
                score,
            )

        if tool == "press_3d":
            tgt = list(call["xyz_mm"])
            depth = float(call.get("press_depth_mm", 20.0))
            app = call.get("approach", "top")
            hover = [tgt[0], tgt[1], tgt[2] + 55.0] if app == "top" else [tgt[0], tgt[1] - 60.0, tgt[2]]
            pressed = [tgt[0], tgt[1], tgt[2] - depth] if app == "top" else [tgt[0], tgt[1] + depth, tgt[2]]
            ik_h = self._solve_with_fallback(arm, hover, approach=app, allow_surface_contact=True)
            ik_p = self._solve_with_fallback(arm, pressed, approach=app, allow_surface_contact=True)
            if not ik_h["ok"] or not ik_p["ok"]:
                return (
                    {"round": round_idx, "tool": "press_3d", "arm": arm, "status": "ik_failed", "controls": 0, "pos_err_mm": max(ik_h["pos_err_mm"], ik_p["pos_err_mm"]), "error": "press_ik_unreachable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            c1, done, succ, score = self._set_gripper(arm, "close", hold_steps=4, tag="press_close")
            total_ctrl += c1
            if not done:
                c2, done, succ, score = self._move_arm_q6(arm, ik_h["q6"], gripper_val=GRIPPER_CLOSE_VAL, tag="press_hover")
                total_ctrl += c2
            if not done:
                c3, done, succ, score = self._move_arm_q6(arm, ik_p["q6"], gripper_val=GRIPPER_CLOSE_VAL, tag="press_contact", max_vel=0.75)
                total_ctrl += c3
            if not done:
                c4, done, succ, score = self._move_arm_q6(arm, ik_h["q6"], gripper_val=GRIPPER_CLOSE_VAL, tag="press_retract")
                total_ctrl += c4
            return (
                {"round": round_idx, "tool": "press_3d", "arm": arm, "status": "ok", "controls": total_ctrl, "pos_err_mm": ik_p["pos_err_mm"]},
                [],
                False,
                done,
                score,
            )

        return ({"round": round_idx, "tool": tool, "status": "error", "controls": 0, "error": "unhandled_tool"}, [], False, False, 0.0)
