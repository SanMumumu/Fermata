"""Universal RoboDojo harness Hierarchical Memory Protocol [S_t; F_t; R_t] + Turn-0 Scene & step_vla.

Zero task name hardcoding, zero human notes:
- Works identically across all 42 tasks & 54 variants using ONLY raw `task_language`, 448x448 public RGB,
  14D proprioception, [PRE-GROUNDED 3D SCENE], and [ENTRY CONTEXT] (entry_type + external_scene_motion).
- Adds `step_vla(steps=32..160)` for compliant closed-loop contact sub-segments executed by frozen WALL-OSS.
- Calibrated ARX-X5 gripper occupancy bounds imported from `embodiment_arx.py`.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from fermata.harness.robodojo.embodiment import (
    OCCUPIED_APERTURE_MAX_ARX,
    OCCUPIED_APERTURE_MIN_ARX,
)
from fermata.harness.robodojo.preground_scene import format_pregrounded_scene_text_dojo

VALID_ARMS = ("left", "right")
VALID_HOME_ARMS = ("both", "left", "right")
VALID_APPROACHES = ("top", "front", "tilted")
VALID_HANDOFF_MODES = ("direct_keep", "table_repaired", "pregrasp_stage")
RECENT_IMAGE_STEPS = 2
MAX_ZOOM_CROPS = 2
RECENT_WINDOW_ROUNDS = 3

PHYSICAL_TOOLS = frozenset(
    {
        "grasp_3d",
        "place_3d",
        "press_3d",
        "move_to",
        "gripper",
        "recover_home",
        "wait",
        "step_vla",
        "return_act",
    }
)

BASE_TOOLS = (
    "observe",
    "ground",
    "compute",
    "grasp_3d",
    "place_3d",
    "press_3d",
    "move_to",
    "gripper",
    "step_vla",
    "recover_home",
    "wait",
    "verify",
)


def allowed_tools(allow_return_act: bool = True) -> tuple[str, ...]:
    return BASE_TOOLS + (("return_act",) if allow_return_act else ())


def detect_occupied_arms_arx(robot_state: dict[str, Any]) -> dict[str, bool]:
    l_ap = float(robot_state.get("left_gripper", 1.0))
    r_ap = float(robot_state.get("right_gripper", 1.0))
    return {
        "left": bool(OCCUPIED_APERTURE_MIN_ARX < l_ap < OCCUPIED_APERTURE_MAX_ARX),
        "right": bool(OCCUPIED_APERTURE_MIN_ARX < r_ap < OCCUPIED_APERTURE_MAX_ARX),
    }


def dojo_system_prompt(allow_return_act: bool = True) -> str:
    ret_doc = (
        "- return_act(handoff_mode='direct_keep'|'table_repaired'|'pregrasp_stage', burst_steps=160): "
        "Hand control to System 1 continuous VLA policy. Use `direct_keep` on round 0 ONLY if System 1 is already "
        "making healthy progress or waiting cleanly for external motion (0-step lossless continuation).\n"
        if allow_return_act
        else ""
    )
    return (
        "You are a precision bimanual robot agent controlling dual ARX-X5 arms under RoboDojo harness [S_t; F_t; R_t].\n"
        "You receive pinned step=0 head view (when available), recent 3-camera public RGB views (cam_head, "
        "cam_left_wrist, cam_right_wrist), expanded 1.8x high-resolution local crops (cyan '+' = target center), "
        "calibrated [PRE-GROUNDED 3D SCENE] with `est_table_z_mm`, 14D proprioception / TCP poses in mm, and [S_t; F_t; R_t].\n\n"
        "UNIVERSAL EMBODIMENT & PROTOCOL RULES:\n"
        "1. World coordinates are in millimeters [x, y, z]: +x right, +y forward, +z up; use calibrated `est_table_z_mm` "
        "(nominal ~765 mm). ARX-X5 fingertips extend ~12.6 mm beyond TCP along the approach axis.\n"
        "2. TURN-0 PRE-GROUNDED SCENE: Objects detected in [PRE-GROUNDED 3D SCENE] already have calibrated 3D `xyz_mm` "
        "and `top_z_mm` — act directly or call `compute(...)` when coordinates are present; call `ground(queries)` only "
        "for missing, occluded, or newly moved objects.\n"
        "3. PERSISTENT MEMORY S_t: Record object identities, colors, numbers, labels, positions, or demonstrated sequences "
        "in `memory_note` before occlusion or motion so they persist permanently in S_t.\n"
        "4. EXACT LOGIC & ARITHMETIC: Use `compute(code=...)` for arithmetic, sorting, ranking, number ordering, or 3D "
        "offset geometry before acting.\n"
        "5. DYNAMIC SCENES & WAITING: Check `external_scene_motion` in [ENTRY CONTEXT]. If another arm, belt, or scene "
        "object is actively moving and System 1 is waiting cleanly, exit immediately via `return_act(handoff_mode='direct_keep')` "
        "on round 0, or call `wait(steps=40)` inside System 2 until the target reaches the reachable workspace.\n"
        "6. COMPLIANT CONTACT SUB-TOOL: For deformable cloth folding, pouring, or tight insertion/screwing after staging "
        "the arms cleanly, you may invoke `step_vla(steps=48..128)` to run frozen continuous VLA control.\n"
        "7. 4-HOOK GUARDRAILS: Never call `grasp_3d`/`press_3d` on an occupied arm (is_holding_object=true); never call "
        "`place_3d` on an empty arm; never repeat a failed or rejected call from F_t.\n"
        "8. ORIGIN RETURN HYGIENE: Once all manipulation subgoals are complete (and the instruction does not require "
        "maintaining contact/grasp), call `recover_home(arms='both', open_grippers=true)` (~65 controls) before step_lim.\n"
        "9. Output STRICT compact JSON with `reasoning` (<= 25 words), `memory_note` (<= 40 words or ''), and `calls` "
        "(1 call per round, or 2 calls if the first is non-physical like `ground`/`compute`).\n\n"
        "Allowed tools:\n"
        "- observe(): refresh live 3-camera views and proprioception (0 steps).\n"
        "- ground(queries=['obj1', ...], plane_z_mm=null): SAM3 + calibrated 3D grounding + 1.8x high-res crop.\n"
        "- compute(code='...'): safe Python math/arithmetic/sorting/geometry evaluator returning exact `result`.\n"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front'|'tilted', yaw_deg=null, lift_mm=70): "
        "closed-loop IK grasp with automatic aperture self-check & micro-offset retry.\n"
        "- place_3d(arm='left'|'right', dest_xyz_mm=[x,y,z], clearance_mm=120, approach='top'|'front', yaw_deg=null, release=true): "
        "guarded lift-transit-place.\n"
        "- press_3d(arm='left'|'right', xyz_mm=[x,y,z], press_depth_mm=20, approach='top'|'front'): closed-finger hover -> press -> retract.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z]|null, delta_mm=[dx,dy,dz]|null, rpy_deg=[r,p,y]|null): absolute or relative move/push/sweep.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close gripper.\n"
        "- step_vla(steps=64): execute N steps (16..160) of frozen System 1 continuous VLA control for compliant contact phases.\n"
        "- recover_home(arms='both'|'left'|'right', open_grippers=true): safely lift and return arm(s) to origin home pose.\n"
        "- wait(steps=40): hold both arms stationary for N steps (10..160) while external scene motion advances.\n"
        "- verify(): measure TCP displacement & gripper deltas since previous round.\n"
        f"{ret_doc}"
    )


def _vec3(val: Any, name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element numeric list, got {val!r}")
    out = [round(float(x), 1) for x in val]
    if not all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values: {out}")
    return out


def parse_and_validate_decision(raw_text: str, *, allow_return_act: bool = True) -> dict[str, Any]:
    text = str(raw_text or "").strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found in model output")
    obj = json.loads(text[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError("Decision must be a JSON object")
    reasoning = str(obj.get("reasoning") or "").strip()[:240]
    memory_note = str(obj.get("memory_note") or "").strip()[:300]
    calls = obj.get("calls")
    if not isinstance(calls, list) or not (1 <= len(calls) <= 2):
        raise ValueError(f"calls must have 1-2 entries, got {calls!r}")

    valid_tools = set(allowed_tools(allow_return_act))
    clean_calls: list[dict[str, Any]] = []
    phys_count = 0
    for c in calls:
        if not isinstance(c, dict):
            raise ValueError("Each call must be a dict")
        tool = str(c.get("tool") or "").strip()
        if tool not in valid_tools:
            raise ValueError(f"Unknown or disallowed tool: {tool!r}")
        if tool in PHYSICAL_TOOLS:
            phys_count += 1
            if phys_count > 1:
                raise ValueError("At most 1 physical tool call allowed per round")
        norm: dict[str, Any] = {"tool": tool}
        if tool in ("observe", "verify"):
            pass
        elif tool == "ground":
            qs = c.get("queries")
            if not isinstance(qs, list) or not (1 <= len(qs) <= 6):
                raise ValueError("ground.queries must have 1-6 phrases")
            norm["queries"] = [str(q).strip()[:80] for q in qs if str(q).strip()]
            if not norm["queries"]:
                raise ValueError("ground.queries empty after strip")
            if c.get("plane_z_mm") is not None:
                norm["plane_z_mm"] = round(float(c["plane_z_mm"]), 1)
        elif tool == "compute":
            code = str(c.get("code") or c.get("expr") or "").strip()
            if not code:
                raise ValueError("compute.code cannot be empty")
            norm["code"] = code[:2048]
        elif tool == "grasp_3d":
            arm = str(c.get("arm") or "")
            if arm not in VALID_ARMS:
                raise ValueError(f"grasp_3d invalid arm: {arm!r}")
            norm["arm"] = arm
            norm["xyz_mm"] = _vec3(c.get("xyz_mm"), "xyz_mm")
            app = str(c.get("approach") or "top")
            norm["approach"] = app if app in VALID_APPROACHES else "top"
            if c.get("yaw_deg") is not None:
                norm["yaw_deg"] = round(float(c["yaw_deg"]), 1)
            norm["lift_mm"] = round(float(c.get("lift_mm") if c.get("lift_mm") is not None else 70.0), 1)
        elif tool == "place_3d":
            arm = str(c.get("arm") or "")
            if arm not in VALID_ARMS:
                raise ValueError(f"place_3d invalid arm: {arm!r}")
            norm["arm"] = arm
            norm["dest_xyz_mm"] = _vec3(c.get("dest_xyz_mm") or c.get("xyz_mm"), "dest_xyz_mm")
            app = str(c.get("approach") or "top")
            norm["approach"] = app if app in VALID_APPROACHES else "top"
            norm["clearance_mm"] = round(float(c.get("clearance_mm") if c.get("clearance_mm") is not None else 120.0), 1)
            if c.get("yaw_deg") is not None:
                norm["yaw_deg"] = round(float(c["yaw_deg"]), 1)
            norm["release"] = bool(True if c.get("release") is None else c["release"])
        elif tool == "press_3d":
            arm = str(c.get("arm") or "")
            if arm not in VALID_ARMS:
                raise ValueError(f"press_3d invalid arm: {arm!r}")
            norm["arm"] = arm
            norm["xyz_mm"] = _vec3(c.get("xyz_mm"), "xyz_mm")
            norm["press_depth_mm"] = round(float(c.get("press_depth_mm") if c.get("press_depth_mm") is not None else 20.0), 1)
            app = str(c.get("approach") or "top")
            norm["approach"] = app if app in VALID_APPROACHES else "top"
        elif tool == "move_to":
            arm = str(c.get("arm") or "")
            if arm not in VALID_ARMS:
                raise ValueError(f"move_to invalid arm: {arm!r}")
            norm["arm"] = arm
            if c.get("xyz_mm") is not None:
                norm["xyz_mm"] = _vec3(c["xyz_mm"], "xyz_mm")
            if c.get("delta_mm") is not None:
                norm["delta_mm"] = _vec3(c["delta_mm"], "delta_mm")
            if "xyz_mm" not in norm and "delta_mm" not in norm:
                raise ValueError("move_to requires xyz_mm or delta_mm")
            if c.get("rpy_deg") is not None:
                norm["rpy_deg"] = _vec3(c["rpy_deg"], "rpy_deg")
        elif tool == "gripper":
            arm = str(c.get("arm") or "")
            st = str(c.get("state") or "")
            if arm not in VALID_ARMS or st not in ("open", "close"):
                raise ValueError(f"gripper invalid arm/state: {arm!r}/{st!r}")
            norm["arm"] = arm
            norm["state"] = st
        elif tool == "step_vla":
            raw_steps = c.get("steps")
            steps_val = 64 if raw_steps is None else int(raw_steps)
            norm["steps"] = max(16, min(160, steps_val))
        elif tool == "recover_home":
            arms = str(c.get("arms") or c.get("arm") or "both")
            if arms not in VALID_HOME_ARMS:
                arms = "both"
            norm["arms"] = arms
            norm["open_grippers"] = bool(True if c.get("open_grippers") is None else c["open_grippers"])
        elif tool == "wait":
            raw_steps = c.get("steps")
            steps_val = 40 if raw_steps is None else int(raw_steps)
            norm["steps"] = max(10, min(160, steps_val))
        elif tool == "return_act":
            hm = str(c.get("handoff_mode") or "table_repaired")
            if hm not in VALID_HANDOFF_MODES:
                hm = "table_repaired"
            norm["handoff_mode"] = hm
            norm["burst_steps"] = int(c.get("burst_steps") or 160)
        clean_calls.append(norm)

    return {"reasoning": reasoning, "memory_note": memory_note, "calls": clean_calls}


def compact_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    keep = (
        "round",
        "tool",
        "status",
        "arm",
        "arms",
        "controls",
        "error",
        "result",
        "pos_err_mm",
        "ee_disp_mm",
        "gripper_after",
        "grasp_confirmed",
        "retry_used",
        "released",
        "handoff_mode",
        "targets",
    )
    return {k: receipt[k] for k in keep if k in receipt and receipt[k] is not None}


def format_harness_prompt(
    instruction: str,
    robot_state: dict[str, Any],
    *,
    history_rounds: list[dict[str, Any]],
    memory_notes: list[dict[str, Any]],
    failure_ledger: list[str],
    recent_step_frames: list[tuple[int, dict[str, np.ndarray]]],
    active_zoom_crops: list[dict[str, Any]],
    round_index: int,
    remaining_controls: int,
    remaining_decisions: int,
    pregrounded_scene: dict[str, Any] | None = None,
    entry_context: dict[str, Any] | None = None,
    allow_return_act: bool = True,
    initial_step0_cams: dict[str, np.ndarray] | None = None,
) -> tuple[str, str, list[np.ndarray], list[str]]:
    """Build universal RoboDojo harness prompt + ordered images (pinned step=0 + recent cams + <=2 1.8x crops)."""
    sys_prompt = dojo_system_prompt(allow_return_act=allow_return_act)

    cutoff = max(0, len(history_rounds) - RECENT_WINDOW_ROUNDS)
    older_summaries = []
    for hr in history_rounds[:cutoff]:
        r_id = hr.get("round", "?")
        tools_str = ",".join(c.get("tool", "?") for c in (hr.get("calls") or []))
        st_str = ",".join(str(rc.get("status", "?")) for rc in (hr.get("receipts") or []))
        note = hr.get("memory_note") or ""
        line = f"R{r_id}: {tools_str} -> {st_str}"
        if note:
            line += f" | note: {note}"
        older_summaries.append(line)

    recent_records = []
    for hr in history_rounds[cutoff:]:
        recent_records.append(
            {
                "round": hr.get("round"),
                "reasoning": hr.get("reasoning", ""),
                "memory_note": hr.get("memory_note", ""),
                "calls": hr.get("calls", []),
                "receipts": [compact_receipt(rc) for rc in (hr.get("receipts") or [])],
            }
        )

    occ = detect_occupied_arms_arx(robot_state)
    images: list[np.ndarray] = []
    image_labels: list[str] = []

    kept_frames = recent_step_frames[-RECENT_IMAGE_STEPS:]
    kept_steps = {int(s) for s, _ in kept_frames}
    if initial_step0_cams is not None and 0 not in kept_steps and "cam_head" in initial_step0_cams:
        images.append(np.asarray(initial_step0_cams["cam_head"], dtype=np.uint8))
        image_labels.append("step0_initial_cam_head")

    for step_idx, cams in kept_frames:
        for cn in ("cam_head", "cam_left_wrist", "cam_right_wrist"):
            if cn in cams and cams[cn] is not None:
                images.append(np.asarray(cams[cn], dtype=np.uint8))
                image_labels.append(f"step{step_idx}_{cn}")

    for crop in active_zoom_crops[-MAX_ZOOM_CROPS:]:
        if crop.get("image") is not None:
            images.append(np.asarray(crop["image"], dtype=np.uint8))
            image_labels.append(f"zoom1.8x_{crop.get('label', 'target')}_{crop.get('camera', 'cam_head')}")

    lines: list[str] = [
        f"Instruction: {instruction}",
        f"Round: {round_index} | remaining_controls={remaining_controls} | remaining_decisions={remaining_decisions}",
    ]
    if entry_context:
        lines.append("[ENTRY CONTEXT]")
        lines.append(json.dumps(entry_context, ensure_ascii=False))

    scene_txt = format_pregrounded_scene_text_dojo(pregrounded_scene)
    if scene_txt:
        lines.append(scene_txt)

    lines.extend(
        [
            "Current Robot State (world mm):",
            json.dumps(
                {
                    "left_tcp_xyz_mm": robot_state.get("left_tcp_xyz_mm"),
                    "right_tcp_xyz_mm": robot_state.get("right_tcp_xyz_mm"),
                    "left_gripper": robot_state.get("left_gripper"),
                    "right_gripper": robot_state.get("right_gripper"),
                    "occupied_arms": occ,
                },
                ensure_ascii=False,
            ),
            f"Images attached in exact order ({len(image_labels)}): {image_labels}",
        ]
    )

    if memory_notes or older_summaries:
        lines.append("\n[S_t PERSISTENT MEMORY]")
        for mn in memory_notes[-8:]:
            lines.append(f"- (R{mn.get('round')}/step{mn.get('step')}): {mn.get('note')}")
        for sm in older_summaries[-8:]:
            lines.append(f"- {sm}")

    if failure_ledger:
        lines.append("\n[F_t FAILURE LEDGER — DO NOT REPEAT]")
        for fl in failure_ledger[-8:]:
            lines.append(f"- {fl}")

    if recent_records:
        lines.append("\n[R_t RECENT ROUNDS]")
        lines.append(json.dumps(recent_records, ensure_ascii=False))

    lines.append("\nOutput strict JSON {reasoning, memory_note, calls}:")
    return sys_prompt, "\n".join(lines), images, image_labels


def decision_output_schema(allow_return_act: bool = True) -> dict[str, Any]:
    """Strict JSON schema for RoboDojo harness structured tool-call output (compatible with the vault teacher client)."""
    tools = list(allowed_tools(allow_return_act))
    item_props: dict[str, Any] = {
        "tool": {"type": "string", "enum": tools},
        "arm": {"anyOf": [{"type": "string", "enum": ["left", "right"]}, {"type": "null"}]},
        "arms": {"anyOf": [{"type": "string", "enum": ["both", "left", "right"]}, {"type": "null"}]},
        "queries": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
        "plane_z_mm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "code": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "xyz_mm": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
        "dest_xyz_mm": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
        "delta_mm": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
        "rpy_deg": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
        "approach": {"anyOf": [{"type": "string", "enum": ["top", "front", "tilted"]}, {"type": "null"}]},
        "yaw_deg": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "lift_mm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "clearance_mm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "press_depth_mm": {"anyOf": [{"type": "number"}, {"type": "null"}]},
        "release": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        "open_grippers": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
        "state": {"anyOf": [{"type": "string", "enum": ["open", "close"]}, {"type": "null"}]},
        "steps": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "handoff_mode": {"anyOf": [{"type": "string", "enum": ["direct_keep", "table_repaired", "pregrasp_stage"]}, {"type": "null"}]},
        "burst_steps": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
    }
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "memory_note": {"type": "string"},
            "calls": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": item_props,
                    "required": list(item_props.keys()),
                    "additionalProperties": False,
                },
            },
        },
        "required": ["reasoning", "memory_note", "calls"],
        "additionalProperties": False,
    }


__all__ = [
    "BASE_TOOLS",
    "MAX_ZOOM_CROPS",
    "PHYSICAL_TOOLS",
    "RECENT_IMAGE_STEPS",
    "RECENT_WINDOW_ROUNDS",
    "VALID_APPROACHES",
    "VALID_ARMS",
    "VALID_HANDOFF_MODES",
    "VALID_HOME_ARMS",
    "allowed_tools",
    "compact_receipt",
    "decision_output_schema",
    "detect_occupied_arms_arx",
    "dojo_system_prompt",
    "format_harness_prompt",
    "parse_and_validate_decision",
]
