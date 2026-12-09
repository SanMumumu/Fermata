"""Fermata harness Protocol: [PRE-GROUNDED 3D SCENE] + [S_t; F_t; R_t] + step_vla + inspect_wrist + dynamic Z bounds.

Strictly task agnostic: contains zero benchmark task names and zero simulator-privileged fields.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from fermata.harness.robotwin.preground_scene import format_pregrounded_scene_text
from fermata.harness.robotwin.perception_server import CAMERAS
from fermata.harness.robotwin.tool_bank import OCCUPIED_APERTURE_MAX, OCCUPIED_APERTURE_MIN
from fermata.harness.ground import sanitize_phrase_core as sanitize_phrase
from fermata.harness.lite.handoff import VALID_HANDOFF_MODES_LITE as VALID_HANDOFF_MODES

VALID_ARMS = ("left", "right")
VALID_GRIPPER_STATES = ("open", "close")
VALID_APPROACHES = ("top", "front")
MAX_CALLS_PER_ROUND = 2
MAX_MOVE_MM = 250.0
RECENT_WINDOW_ROUNDS = 2

PHYSICAL_TOOLS = frozenset(
    {
        "inspect_wrist",
        "press_3d",
        "grasp_3d",
        "place_3d",
        "nudge_3d",
        "step_vla",
        "move",
        "move_to",
        "gripper",
        "return_act",
    }
)

BASE_TOOLS = (
    "observe",
    "ground",
    "inspect_wrist",
    "press_3d",
    "grasp_3d",
    "place_3d",
    "nudge_3d",
    "step_vla",
    "move",
    "move_to",
    "gripper",
    "verify",
)


def allowed_tools(allow_return_act: bool = True) -> tuple[str, ...]:
    return BASE_TOOLS + (("return_act",) if allow_return_act else ())


def detect_occupied_arms(robot_state: dict[str, Any]) -> dict[str, bool]:
    l_ap = float(robot_state.get("left_gripper_aperture", 1.0))
    r_ap = float(robot_state.get("right_gripper_aperture", 1.0))
    return {
        "left": bool(OCCUPIED_APERTURE_MIN < l_ap < OCCUPIED_APERTURE_MAX),
        "right": bool(OCCUPIED_APERTURE_MIN < r_ap < OCCUPIED_APERTURE_MAX),
    }


def generic_system_prompt(allow_return_act: bool = True) -> str:
    return_doc = (
        "- return_act(handoff_mode='direct_keep'|'table_repaired'|'pregrasp_stage', arm='left'|'right'|null, xyz_mm=[x,y,z]|null): "
        "Hand back to System 1 ACT. Use 'direct_keep' on round 0 ONLY when the robot is ALREADY making normal smooth progress without deadlock (0-step lossless continuation). "
        "Use 'table_repaired' after fixing a stall so objects rest stably; 'pregrasp_stage' to hover an open arm 100 mm above xyz_mm.\n"
        if allow_return_act
        else ""
    )
    return (
        "You are a precision bimanual robot recovery agent under Fermata harness.\n"
        "You receive live RGB views (head, left, right), up to 2 recent head frames, up to 2 zoomed 1.8x ground crops "
        "(cyan '+' = center, yellow '+' = top-center), measured proprioception in mm, calibrated [PRE-GROUNDED 3D SCENE] "
        "(with measured tabletop height est_table_z_mm), and hierarchical memory [S_t; F_t; R_t].\n"
        "Strict rules:\n"
        "- World coordinates are in millimeters [x, y, z]: +x right, +y forward, +z up. Always respect measured est_table_z_mm.\n"
        "- OCCUPIED-ARM GUARD: If left_arm_holding_object=true or right_arm_holding_object=true (0.205 < aperture < 0.88), "
        "NEVER call grasp_3d, press_3d, nudge_3d, or gripper(open) on that holding arm! Use place_3d(arm, dest_xyz_mm), step_vla(steps), move/move_to, the other free arm, or return_act.\n"
        "- NEVER repeat any failed, rejected, or zero-progress call listed in F_t (failure_ledger)! Always change arm, coordinates, approach, or tool.\n"
        "- Output STRICT compact JSON: 'reasoning' MUST be 1 concise intent sentence (<= 20 words) and 'calls' MUST contain 1 single tool call.\n"
        "- Use 3D primitives (grasp_3d, place_3d, press_3d, nudge_3d) for large geometric repositioning, and step_vla(steps=80) to execute compliant fine contact insertion/placement/articulation after aligning into the pre-contact funnel.\n\n"
        "Allowed tools:\n"
        "- observe(): refresh views and proprioception.\n"
        "- ground(queries=['obj1', ...]): calibrated metric-depth + multi-view 3D grounding returning xyz_mm, top_z_mm, mid_height_z_mm + 1.8x zoom crop.\n"
        "- inspect_wrist(arm='left'|'right', xyz_mm=[x,y,z]): move free wrist camera 140 mm above target for close-up stereo inspection.\n"
        "- press_3d(arm='left'|'right', xyz_mm=[x,y,z], press_depth_mm=18, approach='top'|'front'): closed-finger hover -> align -> press -> settle -> retract.\n"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front', rpy_deg=null, lift_mm=60): closed-loop 3D pick with automatic empty-grasp retry.\n"
        "- place_3d(arm='left'|'right', dest_xyz_mm=[x,y,z], clearance_mm=120, approach='top'|'front', release=true): safe lift -> transit -> descend -> release -> retract.\n"
        "- nudge_3d(arm='left'|'right', start_xyz_mm=[x,y,z], delta_mm=[dx,dy,dz], approach='top'|'front'): push/slide/open primitive.\n"
        "- step_vla(steps=80): run frozen System 1 visuomotor policy closed-loop for 25..150 steps to absorb mm-scale contact errors, then return updated views.\n"
        "- move(arm='left'|'right', delta_mm=[dx,dy,dz], rot_deg=[rx,ry,rz]): relative EE motion with IK neighborhood search.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z], rpy_deg=[r,p,y]|null): absolute EE motion with IK neighborhood search.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close gripper.\n"
        "- verify(): measure physical changes since previous round.\n"
        f"{return_doc}"
    )


def compact_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    out = {
        "round": receipt.get("round"),
        "tool": receipt.get("tool"),
        "status": receipt.get("status"),
        "controls": receipt.get("native_controls", 0),
    }
    for k in (
        "arm",
        "error",
        "ee_disp_mm",
        "residual_mm",
        "ik_candidate",
        "approach_used",
        "press_depth_mm",
        "vla_steps_executed",
        "aperture_before",
        "aperture_after",
        "aperture_after_close",
        "aperture_after_lift",
        "aperture_after_release",
        "retry_attempted",
        "retry_recovered",
        "grasp_confirmed_nonzero_aperture",
        "released",
        "verify_delta",
        "handoff_spec",
    ):
        if k in receipt and receipt[k] is not None:
            out[k] = receipt[k]
    if "targets" in receipt and isinstance(receipt["targets"], dict):
        ct = {}
        for q, info in receipt["targets"].items():
            insts = []
            for inst in (info.get("instances") or [])[:3]:
                ci = {"id": inst.get("instance_id"), "status": inst.get("status"), "score": inst.get("score")}
                for fk in (
                    "world_xyz_mm",
                    "top_center_xyz_mm",
                    "min_xyz_mm",
                    "max_xyz_mm",
                    "extent_mm",
                    "top_z_mm",
                    "mid_height_z_mm",
                    "view_source",
                    "pose_hint",
                    "rel_left_mm",
                    "rel_right_mm",
                ):
                    if fk in inst and inst[fk] is not None:
                        ci[fk] = inst[fk]
                insts.append(ci)
            ct[q] = {"status": info.get("status"), "instances": insts}
        out["targets"] = ct
    return out


def summarize_round_one_line(round_idx: int, calls: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> str:
    parts = []
    for c, r in zip(calls, receipts):
        tool = c.get("tool", r.get("tool", "?"))
        st = r.get("status", "?")
        if tool == "ground":
            tgs = r.get("targets") or {}
            hits = []
            for q, info in tgs.items():
                insts = info.get("instances") or []
                if insts and insts[0].get("world_xyz_mm"):
                    hits.append(f"{q}:{insts[0]['world_xyz_mm']} top_z={insts[0].get('top_z_mm')}")
                else:
                    hits.append(f"{q}:none")
            parts.append(f"ground({','.join(hits)})")
        elif tool == "step_vla":
            vs = r.get("vla_steps_executed", c.get("steps", 80))
            disp = r.get("ee_disp_mm")
            parts.append(f"step_vla({vs})->{st} disp={disp}mm")
        else:
            arm = c.get("arm", r.get("arm", ""))
            disp = r.get("ee_disp_mm")
            dstr = f" disp={disp}mm" if disp is not None else ""
            parts.append(f"{tool}({arm})->{st}{dstr}")
    if not parts and receipts:
        parts = [f"{r.get('tool')}->{r.get('status')}" for r in receipts]
    return f"r{round_idx}: " + "; ".join(parts)


def format_harness(
    instruction: str,
    robot_state: dict[str, Any],
    history_rounds: list[dict[str, Any]],
    failure_ledger: list[str],
    current_images: dict[str, np.ndarray],
    recent_head_images: list[tuple[int, np.ndarray]],
    zoom_crops: list[dict[str, Any]],
    *,
    pregrounded_scene: dict[str, Any] | None = None,
    est_table_z_mm: float = 740.0,
    allow_return_act: bool = True,
    round_index: int,
    remaining_controls: int,
    remaining_decisions: int,
    remaining_physical_actions: int,
    reentries_used: int = 0,
    max_reentries: int = 2,
    entry_context_hint: str | None = None,
) -> tuple[str, list[np.ndarray], str]:
    """Build Fermata harness multimodal prompt with Turn-0 [PRE-GROUNDED 3D SCENE] + [S_t; F_t; R_t]."""
    sys_prompt = generic_system_prompt(allow_return_act=allow_return_act)

    cutoff = max(0, len(history_rounds) - RECENT_WINDOW_ROUNDS)
    s_t = [
        summarize_round_one_line(int(hr["round"]), hr.get("calls") or [], hr.get("receipts") or [])
        for hr in history_rounds[:cutoff]
    ]
    if int(round_index) >= 1 and pregrounded_scene and (pregrounded_scene.get("objects") or []):
        t0_items = [
            f"{o.get('label')}@{o.get('xyz_mm')}"
            for o in (pregrounded_scene.get("objects") or [])[:6]
            if o.get("xyz_mm") is not None
        ]
        if t0_items:
            s_t = ["t0_scene: " + ", ".join(t0_items)] + s_t
    r_t = [
        {
            "round": int(hr["round"]),
            "calls": hr.get("calls") or [],
            "receipts": [compact_receipt(rc) for rc in (hr.get("receipts") or [])],
        }
        for hr in history_rounds[cutoff:]
    ]

    images: list[np.ndarray] = [current_images[c] for c in CAMERAS]
    img_desc = [
        "[0] current head_camera (224x224)",
        "[1] current left_camera (224x224)",
        "[2] current right_camera (224x224)",
    ]
    for r_prev, head_arr in recent_head_images[-2:]:
        idx = len(images)
        images.append(head_arr)
        img_desc.append(f"[{idx}] prev round r{r_prev} head_camera (224x224)")
    for zc in zoom_crops[:2]:
        idx = len(images)
        images.append(zc["crop_rgb"])
        img_desc.append(
            f"[{idx}] 1.8x zoom crop query='{zc['query']}' ({zc['primary_view']}, cyan '+'=center, yellow '+'=top-center)"
        )

    occ = detect_occupied_arms(robot_state)
    payload: dict[str, Any] = {
        "instruction": instruction,
        "round": int(round_index),
        "est_table_z_mm": round(float(est_table_z_mm), 1),
        "remaining_native_controls": int(remaining_controls),
        "remaining_decisions": int(remaining_decisions),
        "remaining_physical_actions": int(remaining_physical_actions),
        "reentries_used": int(reentries_used),
        "max_reentries": int(max_reentries),
        "robot": {
            "left_ee_xyz_mm": robot_state["left_ee_xyz_mm"],
            "left_tcp_xyz_mm": robot_state.get("left_tcp_xyz_mm"),
            "left_ee_rpy_deg": robot_state["left_ee_rpy_deg"],
            "left_gripper_aperture": robot_state["left_gripper_aperture"],
            "left_arm_holding_object": occ["left"],
            "right_ee_xyz_mm": robot_state["right_ee_xyz_mm"],
            "right_tcp_xyz_mm": robot_state.get("right_tcp_xyz_mm"),
            "right_ee_rpy_deg": robot_state["right_ee_rpy_deg"],
            "right_gripper_aperture": robot_state["right_gripper_aperture"],
            "right_arm_holding_object": occ["right"],
        },
        "S_t_history_summary": s_t[-12:],
        "F_t_failure_ledger": failure_ledger[-12:],
        "R_t_recent_window": r_t,
    }
    if entry_context_hint:
        payload["entry_kinematics"] = entry_context_hint

    scene_block = format_pregrounded_scene_text(pregrounded_scene) if int(round_index) == 0 else ""
    parts = ["Attached images: " + ", ".join(img_desc) + "."]
    if scene_block:
        parts.append(scene_block)
    parts.append("LiteHarness [S_t; F_t; R_t] state (JSON):\n" + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    return sys_prompt, images, "\n".join(parts)


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("No JSON object found in model output")
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("Top-level JSON must be an object")
    return obj


def _vec3(val: Any, name: str, lo: float, hi: float) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element list")
    out = [float(x) for x in val]
    if not all(np.isfinite(x) and lo <= x <= hi for x in out):
        raise ValueError(f"{name}={out} out of bounds [{lo}, {hi}]")
    return [round(x, 1) for x in out]


def _world_xyz_mm(val: Any, name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element list")
    x, y, z = [float(v) for v in val]
    if not (all(np.isfinite([x, y, z])) and -650.0 <= x <= 650.0 and -550.0 <= y <= 550.0 and 590.0 <= z <= 1350.0):
        raise ValueError(f"{name}={[x, y, z]} out of calibrated workspace bounds")
    return [round(x, 1), round(y, 1), round(z, 1)]


def parse_and_validate_decision(raw_text: str, *, allow_return_act: bool = True) -> dict[str, Any]:
    obj = _extract_json_object(raw_text)
    reasoning = str(obj.get("reasoning", "")).strip()[:240]
    calls_raw = obj.get("calls")
    if not isinstance(calls_raw, list) or not (1 <= len(calls_raw) <= MAX_CALLS_PER_ROUND):
        raise ValueError(f"calls must be a list of length 1..{MAX_CALLS_PER_ROUND}")

    allowed = set(allowed_tools(allow_return_act))
    validated: list[dict[str, Any]] = []
    phys_seen = 0

    for item in calls_raw:
        if not isinstance(item, dict):
            raise ValueError("Each call must be a dict")
        tool = str(item.get("tool", "")).strip()
        if tool not in allowed:
            raise ValueError(f"Tool {tool!r} not in allowed tools {sorted(allowed)}")

        if tool in PHYSICAL_TOOLS:
            phys_seen += 1
            if phys_seen > 1:
                break

        if tool in ("observe", "verify"):
            validated.append({"tool": tool})

        elif tool == "ground":
            qs = item.get("queries")
            if isinstance(qs, str):
                qs = [qs]
            if not isinstance(qs, list) or not (1 <= len(qs) <= 4):
                raise ValueError("ground.queries must be 1..4 strings")
            validated.append({"tool": "ground", "queries": [sanitize_phrase(q) for q in qs]})

        elif tool == "inspect_wrist":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"inspect_wrist invalid arm {arm!r}")
            xyz = _world_xyz_mm(item.get("xyz_mm"), "xyz_mm")
            validated.append({"tool": "inspect_wrist", "arm": arm, "xyz_mm": xyz})

        elif tool == "step_vla":
            steps = int(round(float(item.get("steps", 80))))
            steps = int(np.clip(steps, 25, 150))
            validated.append({"tool": "step_vla", "steps": steps})

        elif tool == "press_3d":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"press_3d invalid arm {arm!r}")
            xyz = _world_xyz_mm(item.get("xyz_mm"), "xyz_mm")
            depth = float(np.clip(float(item.get("press_depth_mm", 18.0)), 5.0, 60.0))
            app = str(item.get("approach", "top")).strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            validated.append(
                {"tool": "press_3d", "arm": arm, "xyz_mm": xyz, "press_depth_mm": round(depth, 1), "approach": app}
            )

        elif tool == "grasp_3d":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"grasp_3d invalid arm {arm!r}")
            xyz = _world_xyz_mm(item.get("xyz_mm"), "xyz_mm")
            app = str(item.get("approach", "top")).strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            rpy = item.get("rpy_deg")
            rpy_val = None if rpy is None else _vec3(rpy, "rpy_deg", -180.0, 180.0)
            lift = float(np.clip(float(item.get("lift_mm", 60.0)), 0.0, 180.0))
            validated.append(
                {"tool": "grasp_3d", "arm": arm, "xyz_mm": xyz, "approach": app, "rpy_deg": rpy_val, "lift_mm": round(lift, 1)}
            )

        elif tool == "place_3d":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"place_3d invalid arm {arm!r}")
            dest = _world_xyz_mm(item.get("dest_xyz_mm"), "dest_xyz_mm")
            clearance = float(np.clip(float(item.get("clearance_mm", 120.0)), 50.0, 220.0))
            app = str(item.get("approach", "top")).strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            release = bool(item.get("release", True))
            validated.append(
                {
                    "tool": "place_3d",
                    "arm": arm,
                    "dest_xyz_mm": dest,
                    "clearance_mm": round(clearance, 1),
                    "approach": app,
                    "release": release,
                }
            )

        elif tool == "nudge_3d":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"nudge_3d invalid arm {arm!r}")
            start = _world_xyz_mm(item.get("start_xyz_mm"), "start_xyz_mm")
            delta = _vec3(item.get("delta_mm"), "delta_mm", -MAX_MOVE_MM, MAX_MOVE_MM)
            app = str(item.get("approach", "top")).strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            validated.append(
                {"tool": "nudge_3d", "arm": arm, "start_xyz_mm": start, "delta_mm": delta, "approach": app}
            )

        elif tool == "move":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"move invalid arm {arm!r}")
            delta = _vec3(item.get("delta_mm", [0.0, 0.0, 0.0]), "delta_mm", -MAX_MOVE_MM, MAX_MOVE_MM)
            rot = _vec3(item.get("rot_deg", [0.0, 0.0, 0.0]), "rot_deg", -90.0, 90.0)
            validated.append({"tool": "move", "arm": arm, "delta_mm": delta, "rot_deg": rot})

        elif tool == "move_to":
            arm = str(item.get("arm", "")).strip().lower()
            if arm not in VALID_ARMS:
                raise ValueError(f"move_to invalid arm {arm!r}")
            xyz = _world_xyz_mm(item.get("xyz_mm"), "xyz_mm")
            rpy = item.get("rpy_deg")
            rpy_val = None if rpy is None else _vec3(rpy, "rpy_deg", -180.0, 180.0)
            validated.append({"tool": "move_to", "arm": arm, "xyz_mm": xyz, "rpy_deg": rpy_val})

        elif tool == "gripper":
            arm = str(item.get("arm", "")).strip().lower()
            state = str(item.get("state", "")).strip().lower()
            if arm not in VALID_ARMS or state not in VALID_GRIPPER_STATES:
                raise ValueError(f"gripper invalid arm/state: {arm!r}, {state!r}")
            validated.append({"tool": "gripper", "arm": arm, "state": state})

        elif tool == "return_act":
            hmode = str(item.get("handoff_mode") or "table_repaired").strip().lower()
            if hmode not in VALID_HANDOFF_MODES:
                hmode = "table_repaired"
            out_c: dict[str, Any] = {"tool": "return_act", "handoff_mode": hmode}
            if item.get("arm") in VALID_ARMS:
                out_c["arm"] = str(item["arm"]).lower()
            if item.get("xyz_mm") is not None:
                try:
                    out_c["xyz_mm"] = _world_xyz_mm(item["xyz_mm"], "xyz_mm")
                except ValueError:
                    pass
            if item.get("approach") in VALID_APPROACHES:
                out_c["approach"] = str(item["approach"]).lower()
            validated.append(out_c)

    if not validated:
        raise ValueError("No valid calls parsed")
    return {"reasoning": reasoning, "calls": validated}


__all__ = [
    "BASE_TOOLS",
    "PHYSICAL_TOOLS",
    "VALID_HANDOFF_MODES",
    "allowed_tools",
    "compact_receipt",
    "detect_occupied_arms",
    "format_harness",
    "generic_system_prompt",
    "parse_and_validate_decision",
    "summarize_round_one_line",
]
