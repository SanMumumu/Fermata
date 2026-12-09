"""ARX-X5 4-Hook Universal Tool Bank & Fault-Tolerant IK Executor (RoboDojo harness).

Four universal, task agnostic guardrails calibrated for Dual ARX-X5:
  1. Dynamic safety floor derived from calibrated `est_table_z_m` (+14mm TCP top clearance; +4mm press contact).
  2. Closed-loop `grasp_3d` post-close aperture self-check (`EMPTY_GRASP_APERTURE_THRESH_ARX`) with 1 automatic
     local micro-offset retry when fingers close on empty air (zero extra VLM round).
  3. 4-Hook Action Guards:
     - Occupied-Arm Guard (blocks grasp/press/accidental open on holding arm)
     - Empty-Arm Guard (blocks `place_3d` on empty arm)
     - Suspended/Self-TCP `press_3d` Guard (blocks pressing in thin air or on own TCP)
     - Inter-arm convex-hull clearance (>= 20mm) + WristCollisionTable self-collision clamp
  4. Safe lifted `recover_home` (Origin Return hygiene), `compute(code)` sandbox, and `step_vla(steps)`
     callback driving frozen WALL-OSS + blake2b rolling noise for compliant contact sub-segments.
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
from fermata.harness.robodojo.primitives_base import extract_robot_state_dict, pack_qpos14_from_obs
from fermata.harness.robodojo.embodiment import (
    ARX_X5_ROBODOJO,
    EMPTY_GRASP_APERTURE_THRESH_ARX,
    EmbodimentConfigDojo,
    IDLE_OPEN_TARGET_THRESH_ARX,
    OCCUPIED_APERTURE_MAX_ARX,
    OCCUPIED_APERTURE_MIN_ARX,
)
from fermata.harness.robodojo.ground import DojoGrounder
from fermata.harness.robodojo.protocol import detect_occupied_arms_arx


def dynamic_arx_z_floor_m(
    est_table_z_m: float | None,
    *,
    approach: str = "top",
    allow_surface_contact: bool = False,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
) -> float:
    """Compute safe TCP Z floor (m) dynamically from calibrated `est_table_z_m`."""
    tz = float(cfg.nominal_table_z_m if est_table_z_m is None else est_table_z_m)
    # ARX-X5 physical fingertips extend ~12.6mm beyond TCP along approach axis.
    if approach == "top":
        margin = 0.009 if allow_surface_contact else 0.0125
    else:
        margin = 0.002 if allow_surface_contact else 0.008
    return float(np.clip(tz + margin, cfg.table_z_range_m[0], cfg.table_z_range_m[1] + 0.030))


class DojoPrimitiveExecutor:
    """Executes RoboDojo harness tool calls cleanly against any RoboDojo step + step_vla callbacks."""

    def __init__(
        self,
        kinematics: DualARXKinematics,
        step_fn: Callable[[np.ndarray, str], tuple[dict[str, Any], bool, bool, float]],
        get_obs_fn: Callable[[], dict[str, Any]],
        *,
        grounder: DojoGrounder | None = None,
        step_vla_fn: Callable[[int], tuple[int, bool, bool, float, str]] | None = None,
        home_qpos14: np.ndarray | None = None,
        est_table_z_m: float | None = None,
        cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    ) -> None:
        self.kin = kinematics
        self.step_fn = step_fn
        self.get_obs_fn = get_obs_fn
        self.grounder = grounder
        self.step_vla_fn = step_vla_fn
        self.cfg = cfg
        self.est_table_z_m = float(cfg.nominal_table_z_m if est_table_z_m is None else est_table_z_m)
        if home_qpos14 is not None:
            self.home_qpos14 = np.asarray(home_qpos14, dtype=float).reshape(14).copy()
        else:
            self.home_qpos14 = np.concatenate(
                [DEFAULT_HOME_ARM_QPOS, [GRIPPER_OPEN_VAL], DEFAULT_HOME_ARM_QPOS, [GRIPPER_OPEN_VAL]]
            )
        self._last_verify_state: dict[str, Any] | None = None

    def set_est_table_z_m(self, est_table_z_m: float) -> None:
        self.est_table_z_m = float(np.clip(est_table_z_m, self.cfg.table_z_range_m[0], self.cfg.table_z_range_m[1]))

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
        max_vel: float = 2.25,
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
        if self.kin.bimanual_clearance_m(q_goal[:6], q_goal[7:13]) < 0.020:
            raise ValueError("bimanual_clearance_guard: target arm configuration violates 20mm inter-arm clearance")
        traj = self.kin.interpolate_joint_trajectory(
            q_start, q_goal, max_joint_vel_rad_s=max_vel, min_steps=4, max_steps=36
        )
        return self._run_trajectory(traj, tag)

    def _set_gripper(self, arm: str, state: str, *, hold_steps: int = 6, tag: str = "gripper") -> tuple[int, bool, bool, float]:
        q_cur = self._current_q14()
        idx = 6 if arm == "left" else 13
        if state == "open" and float(q_cur[idx]) >= 0.90:
            return 0, False, False, 0.0
        target_val = GRIPPER_OPEN_VAL if state == "open" else GRIPPER_CLOSE_VAL
        q_goal = q_cur.copy()
        q_goal[idx] = target_val
        ramp = self.kin.interpolate_joint_trajectory(q_cur, q_goal, min_steps=3, max_steps=6)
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
        z_floor = dynamic_arx_z_floor_m(
            self.est_table_z_m,
            approach=approach if rpy_deg is None else "custom",
            allow_surface_contact=allow_surface_contact,
            cfg=self.cfg,
        )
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

    def clean_idle_arms_hygiene(self) -> tuple[int, bool, bool, float]:
        """Hook 4: Open any non-holding idle arm whose gripper drifted partially closed (< IDLE_OPEN_TARGET_THRESH_ARX)."""
        q_cur = self._current_q14()
        rstate = extract_robot_state_dict(self.kin, q_cur)
        occ = detect_occupied_arms_arx(rstate)
        total_ctrl = 0
        done, succ, score = False, False, 0.0
        for arm, idx in (("left", 6), ("right", 13)):
            if done:
                break
            ap = float(q_cur[idx])
            if (not occ[arm]) and ap < IDLE_OPEN_TARGET_THRESH_ARX:
                c, done, succ, score = self._set_gripper(arm, "open", hold_steps=6, tag=f"hygiene_open_{arm}")
                total_ctrl += c
        return total_ctrl, done, succ, score

    def safe_recover_home(
        self,
        arms: str = "both",
        *,
        open_grippers: bool = True,
        lift_before_home_mm: float = 75.0,
    ) -> tuple[int, bool, bool, float]:
        """Safe Origin Return: lifts arms clear of tabletop objects before smoothly returning to origin home."""
        total_ctrl = 0
        done, succ, score = False, False, 0.0
        q_cur = self._current_q14()
        rstate = extract_robot_state_dict(self.kin, q_cur)
        safe_z_mm = self.est_table_z_m * 1000.0 + float(lift_before_home_mm)

        # First lift any arm currently low over the table so returning home never knocks over placed items
        target_arms = ("left", "right") if arms == "both" else (arms,)
        for a in target_arms:
            if done:
                break
            tcp = rstate[f"{a}_tcp_xyz_mm"]
            if float(tcp[2]) < safe_z_mm - 15.0:
                ik_up = self._solve_with_fallback(a, [tcp[0], tcp[1], safe_z_mm], approach="top", prefer_continuous=True)
                if ik_up["ok"]:
                    try:
                        c, done, succ, score = self._move_arm_q6(
                            a,
                            ik_up["q6"],
                            gripper_val=(GRIPPER_OPEN_VAL if open_grippers else None),
                            tag=f"home_lift_{a}",
                            max_vel=2.1,
                        )
                        total_ctrl += c
                    except ValueError:
                        pass

        if done:
            return total_ctrl, done, succ, score

        q_now = self._current_q14()
        q_goal = q_now.copy()
        if arms in ("left", "both"):
            q_goal[:6] = self.home_qpos14[:6]
            if open_grippers:
                q_goal[6] = GRIPPER_OPEN_VAL
        if arms in ("right", "both"):
            q_goal[7:13] = self.home_qpos14[7:13]
            if open_grippers:
                q_goal[13] = GRIPPER_OPEN_VAL
        traj = self.kin.interpolate_joint_trajectory(q_now, q_goal, max_joint_vel_rad_s=2.2, min_steps=8, max_steps=28)
        hold = np.repeat(q_goal[None, :], 4, axis=0)
        c2, done, succ, score = self._run_trajectory(np.vstack([traj, hold]), "recover_home")
        return total_ctrl + c2, done, succ, score

    def execute_call(
        self,
        call: dict[str, Any],
        round_idx: int,
        cam_images: dict[str, np.ndarray],
    ) -> tuple[dict[str, Any], list[dict[str, Any]], bool, bool, float]:
        """Execute one validated RoboDojo harness tool call."""
        tool = call["tool"]
        q_before = self._current_q14()
        rstate_before = extract_robot_state_dict(self.kin, q_before)
        occ = detect_occupied_arms_arx(rstate_before)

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
            targets, new_crops, depth_calib = self.grounder.perceive_and_localize(
                cam_images,
                call["queries"],
                qpos14=q_before,
                plane_z_mm=call.get("plane_z_mm"),
                max_zoom_crops=2,
                need_depth=True,
            )
            if depth_calib and depth_calib.get("est_table_z_m") is not None:
                self.set_est_table_z_m(float(depth_calib["est_table_z_m"]))
            found = sum(t["count"] for t in targets.values())
            return (
                {
                    "round": round_idx,
                    "tool": "ground",
                    "status": "ok" if found > 0 else "empty",
                    "controls": 0,
                    "est_table_z_mm": round(self.est_table_z_m * 1000.0, 1),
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

        if tool == "step_vla":
            if self.step_vla_fn is None:
                return (
                    {"round": round_idx, "tool": "step_vla", "status": "error", "controls": 0, "error": "step_vla_unavailable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            n_req = max(16, min(160, int(call.get("steps") or 64)))
            n_run, done, succ, score, stop_note = self.step_vla_fn(n_req)
            return (
                {
                    "round": round_idx,
                    "tool": "step_vla",
                    "status": "ok",
                    "controls": int(n_run),
                    "result": stop_note,
                },
                [],
                False,
                bool(done),
                float(score),
            )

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
                        "controls": 0,
                        "error": str(vexc),
                    },
                    [],
                    False,
                    False,
                    0.0,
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
            return ({"round": round_idx, "tool": "wait", "status": "ok", "controls": total_ctrl}, [], False, done, score)

        if tool == "recover_home":
            arms = str(call.get("arms", "both"))
            open_g = bool(call.get("open_grippers", True))
            total_ctrl, done, succ, score = self.safe_recover_home(arms=arms, open_grippers=open_g)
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
                tcp_z_mm = float(rstate_before[f"{arm}_tcp_xyz_mm"][2])
                if tcp_z_mm > self.est_table_z_m * 1000.0 + 180.0:
                    return (
                        {
                            "round": round_idx,
                            "tool": "gripper",
                            "arm": arm,
                            "status": "rejected",
                            "controls": 0,
                            "error": "occupied_arm_midair_drop_guard: arm is holding an object high in midair; use place_3d instead",
                        },
                        [],
                        False,
                        False,
                        0.0,
                    )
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

        # Hook 3A: Occupied-Arm Guard on grasp_3d & press_3d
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

        # Hook 3B: Empty-Arm Guard on place_3d
        if tool == "place_3d" and (not occ[arm]):
            return (
                {
                    "round": round_idx,
                    "tool": "place_3d",
                    "arm": arm,
                    "status": "rejected",
                    "controls": 0,
                    "error": f"empty_arm_place_guard: {arm} gripper is not holding an object (aperture={rstate_before[f'{arm}_gripper']}); call grasp_3d first or check other arm",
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

            pre = [tgt[0], tgt[1], tgt[2] + 85.0] if app == "top" else [tgt[0], tgt[1] - 85.0, tgt[2] + 25.0]
            ik_pre = self._solve_with_fallback(arm, pre, approach=app, yaw_deg=yaw)
            ik_grasp = self._solve_with_fallback(arm, tgt, approach=app, yaw_deg=yaw, allow_surface_contact=False)
            if not ik_pre["ok"] or not ik_grasp["ok"]:
                return (
                    {
                        "round": round_idx,
                        "tool": "grasp_3d",
                        "arm": arm,
                        "status": "ik_failed",
                        "controls": 0,
                        "pos_err_mm": round(float(max(ik_pre["pos_err_mm"], ik_grasp["pos_err_mm"])), 2),
                        "error": "grasp_ik_unreachable",
                    },
                    [],
                    False,
                    False,
                    0.0,
                )

            perr = float(ik_grasp["pos_err_mm"])
            c1, done, succ, score = self._set_gripper(arm, "open", hold_steps=3, tag="grasp_open")
            total_ctrl += c1
            if not done:
                c2, done, succ, score = self._move_arm_q6(
                    arm, ik_pre["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="grasp_pre", max_vel=2.25
                )
                total_ctrl += c2
            if not done:
                c3, done, succ, score = self._move_arm_q6(
                    arm, ik_grasp["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="grasp_contact", max_vel=1.30
                )
                total_ctrl += c3
            if not done:
                c4, done, succ, score = self._set_gripper(arm, "close", hold_steps=8, tag="grasp_close")
                total_ctrl += c4

            # Hook 2: Fast in-place pre-lift micro-retry when fingers close on empty air (no retreat to pre!)
            qa0 = self._current_q14()
            ga0 = float(qa0[6] if arm == "left" else qa0[13])
            retry_used = False
            if (not done) and (ga0 <= EMPTY_GRASP_APERTURE_THRESH_ARX):
                retry_tgt = [tgt[0], tgt[1], tgt[2] - 8.0] if app == "top" else [tgt[0], tgt[1] + 10.0, tgt[2] - 5.0]
                ik_retry = self._solve_with_fallback(
                    arm, retry_tgt, approach=app, yaw_deg=yaw, allow_surface_contact=True, prefer_continuous=True
                )
                if ik_retry["ok"]:
                    retry_used = True
                    r1, done, succ, score = self._set_gripper(arm, "open", hold_steps=3, tag="grasp_retry_open")
                    total_ctrl += r1
                    if not done:
                        r2, done, succ, score = self._move_arm_q6(
                            arm, ik_retry["q6"], gripper_val=GRIPPER_OPEN_VAL, tag="grasp_retry_contact", max_vel=1.15
                        )
                        total_ctrl += r2
                    if not done:
                        r3, done, succ, score = self._set_gripper(arm, "close", hold_steps=8, tag="grasp_retry_close")
                        total_ctrl += r3
                    tgt = retry_tgt
                    perr = float(ik_retry["pos_err_mm"])

            if (not done) and lift > 5.0:
                ik_lift = self._solve_with_fallback(
                    arm, [tgt[0], tgt[1], tgt[2] + lift], approach=app, yaw_deg=yaw, prefer_continuous=True
                )
                if ik_lift["ok"]:
                    c5, done, succ, score = self._move_arm_q6(
                        arm, ik_lift["q6"], gripper_val=GRIPPER_CLOSE_VAL, tag="grasp_lift", max_vel=2.0
                    )
                    total_ctrl += c5

            qa_fin = self._current_q14()
            g_fin = round(float(qa_fin[6] if arm == "left" else qa_fin[13]), 3)
            grasp_ok = bool(OCCUPIED_APERTURE_MIN_ARX < g_fin < OCCUPIED_APERTURE_MAX_ARX)
            return (
                {
                    "round": round_idx,
                    "tool": "grasp_3d",
                    "arm": arm,
                    "status": "ok" if grasp_ok else "empty_grasp",
                    "controls": total_ctrl,
                    "pos_err_mm": round(perr, 2),
                    "gripper_after": g_fin,
                    "grasp_confirmed": grasp_ok,
                    "retry_used": retry_used,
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
            clr = float(call.get("clearance_mm", 80.0))
            rel = bool(call.get("release", True))
            cur_xyz = list(rstate_before[f"{arm}_tcp_xyz_mm"])
            lift_z = max(cur_xyz[2] + 45.0, dest[2] + clr)
            ik_up = self._solve_with_fallback(arm, [cur_xyz[0], cur_xyz[1], lift_z], approach=app, yaw_deg=yaw, prefer_continuous=True)
            ik_above = self._solve_with_fallback(arm, [dest[0], dest[1], lift_z], approach=app, yaw_deg=yaw, prefer_continuous=True)
            ik_dest = self._solve_with_fallback(arm, dest, approach=app, yaw_deg=yaw, prefer_continuous=True)
            if not ik_dest["ok"]:
                return (
                    {"round": round_idx, "tool": "place_3d", "arm": arm, "status": "ik_failed", "controls": 0, "pos_err_mm": ik_dest["pos_err_mm"], "error": "place_ik_unreachable"},
                    [],
                    False,
                    False,
                    0.0,
                )
            hold_g = GRIPPER_CLOSE_VAL
            if ik_up["ok"]:
                c1, done, succ, score = self._move_arm_q6(arm, ik_up["q6"], gripper_val=hold_g, tag="place_lift")
                total_ctrl += c1
            if not done and ik_above["ok"]:
                c2, done, succ, score = self._move_arm_q6(arm, ik_above["q6"], gripper_val=hold_g, tag="place_transit")
                total_ctrl += c2
            if not done:
                c3, done, succ, score = self._move_arm_q6(arm, ik_dest["q6"], gripper_val=hold_g, tag="place_contact", max_vel=1.30)
                total_ctrl += c3
            if not done and rel:
                c4, done, succ, score = self._set_gripper(arm, "open", hold_steps=5, tag="place_release")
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
            # Hook 3C: Suspended / Self-TCP press_3d Guard
            est_tz_mm = self.est_table_z_m * 1000.0
            if float(tgt[2]) > est_tz_mm + 280.0:
                return (
                    {
                        "round": round_idx,
                        "tool": "press_3d",
                        "arm": arm,
                        "status": "rejected",
                        "controls": 0,
                        "error": f"suspended_press_guard: target z={tgt[2]:.1f}mm is >280mm above calibrated table ({est_tz_mm:.1f}mm)",
                    },
                    [],
                    False,
                    False,
                    0.0,
                )
            cur_tcp = np.asarray(rstate_before[f"{arm}_tcp_xyz_mm"], dtype=float)
            if float(np.linalg.norm(np.asarray(tgt, dtype=float) - cur_tcp)) < 25.0 and float(tgt[2]) > est_tz_mm + 95.0:
                return (
                    {
                        "round": round_idx,
                        "tool": "press_3d",
                        "arm": arm,
                        "status": "rejected",
                        "controls": 0,
                        "error": "self_tcp_press_guard: press target overlaps current elevated TCP position",
                    },
                    [],
                    False,
                    False,
                    0.0,
                )

            depth = float(call.get("press_depth_mm", 26.0))
            app = call.get("approach", "top")
            hover = [tgt[0], tgt[1], tgt[2] + 65.0] if app == "top" else [tgt[0], tgt[1] - 60.0, tgt[2]]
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


__all__ = [
    "DojoPrimitiveExecutor",
    "dynamic_arx_z_floor_m",
]
