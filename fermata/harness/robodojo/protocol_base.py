"""Plan A/B Universal RoboDojo LiteHarness [S_t; F_t; R_t] Hierarchical Memory Protocol.

Designed specifically to support all 42 RoboDojo tasks across Plan A (VLAct) and Plan B (Wall-OSS):
- S_t (history_summary + persistent memory_notes): preserves pre-occlusion landmarks, object colors/positions,
  demonstrated sorting sequences, and swap tracking for Memory-6 tasks!
- F_t (failure_ledger): explicit ledger of failed IK/ground/compute/zero-progress actions and stalled S1 bursts.
- R_t (recent_window): full receipts/calls for recent rounds + last 3 steps RGB views + up to 2x local zoom crops.
- Tools: observe, ground, compute, grasp_3d, place_3d, press_3d, move_to, gripper, recover_home, verify, return_act.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

VALID_ARMS = ("left", "right")
VALID_HOME_ARMS = ("both", "left", "right")
VALID_APPROACHES = ("top", "front", "tilted")
VALID_HANDOFF_MODES = ("direct_keep", "table_repaired", "pregrasp_stage")
RECENT_IMAGE_STEPS = 3
MAX_ZOOM_CROPS = 2
RECENT_WINDOW_ROUNDS = 3
ARM_HOLDING_MIN = 0.08
ARM_HOLDING_MAX = 0.85

PHYSICAL_TOOLS = frozenset({"grasp_3d", "place_3d", "press_3d", "move_to", "gripper", "recover_home", "wait", "return_act"})
BASE_TOOLS = (
    "observe",
    "ground",
    "compute",
    "grasp_3d",
    "place_3d",
    "press_3d",
    "move_to",
    "gripper",
    "recover_home",
    "wait",
    "verify",
)


def allowed_tools(allow_return_act: bool = True) -> tuple[str, ...]:
    return BASE_TOOLS + (("return_act",) if allow_return_act else ())


def detect_occupied_arms(robot_state: dict[str, Any]) -> dict[str, bool]:
    l_ap = float(robot_state.get("left_gripper", 1.0))
    r_ap = float(robot_state.get("right_gripper", 1.0))
    return {
        "left": bool(ARM_HOLDING_MIN < l_ap < ARM_HOLDING_MAX),
        "right": bool(ARM_HOLDING_MIN < r_ap < ARM_HOLDING_MAX),
    }


def robodojo_system_prompt(allow_return_act: bool = True, *, zero_human_notes: bool = True) -> str:
    del zero_human_notes  # Strictly universal embodiment/protocol prompt (0 task specific rules/notes!)
    ret_doc = (
        "- return_act(handoff_mode='direct_keep'|'table_repaired'|'pregrasp_stage', burst_steps=160): "
        "Hand control to System 1 continuous VLA policy for reactive contact/execution; control re-enters LiteHarness if stalled.\n"
        if allow_return_act
        else ""
    )
    return (
        "You are a precision bimanual robot agent controlling dual ARX-X5 arms under LiteHarness [S_t; F_t; R_t].\n"
        "You receive the pinned step=0 initial head view (if scrolled out of the recent window), the last 3 steps of public "
        "RGB observations (cam_head, cam_left_wrist, cam_right_wrist), up to 2x zoomed local crops around grounded targets "
        "(cyan '+' = center), 14D proprioception / TCP poses in mm, and hierarchical memory [S_t; F_t; R_t].\n\n"
        "UNIVERSAL EMBODIMENT & PROTOCOL RULES:\n"
        "1. World coordinates are in millimeters [x, y, z]: +x right, +y forward, +z up; tabletop z ~ 765 mm. "
        "ARX-X5 physical fingertips extend ~12.6 mm beyond TCP along the approach axis.\n"
        "2. PERSISTENT MEMORY S_t: Whenever you observe object identities, colors, numbers, positions, or demonstrated motion "
        "before occlusion or scene changes, record the exact mapping in `memory_note` so it persists permanently in S_t.\n"
        "3. EXACT COMPUTATION: Use `compute(code=...)` for arithmetic, ordering, logic, or 3D offset geometry before moving.\n"
        "4. DYNAMIC SCENES / WAITING: Use `wait(steps=40)` to hold both arms stationary while advancing physics if another "
        "agent, mechanism, conveyor, or liquid is moving; do not move arms prematurely during an external demonstration.\n"
        "5. OCCUPIED-ARM GUARD: If an arm currently holds an object (0.08 < gripper < 0.85), NEVER call grasp_3d, press_3d, "
        "or gripper('open') on that arm unless intentionally releasing at the destination via place_3d.\n"
        "6. COMPLETION & BUDGET HYGIENE: Track `remaining_controls` and `remaining_decisions`. Once all manipulation subgoals "
        "are satisfied (and the instruction does not require maintaining grasp or contact at termination), call "
        "`recover_home(arms='both', open_grippers=true)` (~65 controls) with enough remaining controls before step_lim expires.\n"
        "7. FAILURE LEDGER F_t: NEVER repeat a failed, rejected, or zero-progress call listed in F_t. Change arm, coordinates, approach, or tool.\n"
        "8. Output STRICT compact JSON with `reasoning` (<= 25 words), optional `memory_note` (<= 40 words, empty string if no new fact), "
        "and `calls` (1 tool call per round; at most 2 if first is non-physical like ground/compute).\n\n"
        "Allowed tools:\n"
        "- observe(): refresh live 3-camera views and proprioception (0 control steps).\n"
        "- ground(queries=['obj1', ...], plane_z_mm=null): SAM3 multi-instance open-vocab 3D grounding + 2x local zoom crop.\n"
        "- compute(code='...'): safe Python math/arithmetic/geometry evaluator returning exact `result`.\n"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front'|'tilted', yaw_deg=null, lift_mm=70): fault-tolerant IK grasp.\n"
        "- place_3d(arm='left'|'right', dest_xyz_mm=[x,y,z], clearance_mm=120, approach='top'|'front', yaw_deg=null, release=true): safe lift-transit-place.\n"
        "- press_3d(arm='left'|'right', xyz_mm=[x,y,z], press_depth_mm=20, approach='top'|'front'): closed-finger hover -> press -> retract.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z]|null, delta_mm=[dx,dy,dz]|null, rpy_deg=[r,p,y]|null): absolute or relative push/sweep/move.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close gripper.\n"
        "- recover_home(arms='both'|'left'|'right', open_grippers=true): return arm(s) to canonical origin home pose.\n"
        "- wait(steps=40): hold current dual-arm pose stationary for N control steps (10..160) to observe dynamic scene motion.\n"
        "- verify(): measure TCP displacement & gripper deltas since previous round.\n"
        f"{ret_doc}"
    )


def decision_output_schema(allow_return_act: bool = True) -> dict[str, Any]:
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


def _vec3(val: Any, name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element numeric list, got {val!r}")
    out = [round(float(x), 1) for x in val]
    if not all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values: {out}")
    return out


def parse_and_validate_decision(raw_text: str, *, allow_return_act: bool = True) -> dict[str, Any]:
    text = raw_text.strip()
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
            code = str(c.get("code") or "").strip()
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
        "remaining_controls",
        "remaining_decisions",
        "error",
        "result",
        "pos_err_mm",
        "ee_disp_mm",
        "gripper_after",
        "grasp_confirmed",
        "released",
        "handoff_mode",
        "targets",
    )
    return {k: receipt[k] for k in keep if k in receipt and receipt[k] is not None}


def format_lite_harness_prompt(
    instruction: str,
    task_name: str,
    dimension: str,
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
    allow_return_act: bool = True,
    zero_human_notes: bool = True,
    initial_step0_cams: dict[str, np.ndarray] | None = None,
) -> tuple[str, str, list[np.ndarray], list[str]]:
    """Build universal [S_t; F_t; R_t] prompt and ordered image list (pinned step=0 + last 3 steps RGB + <=2 2x zoom crops)."""
    del task_name, dimension  # Strictly zero task specific prompt rules or human notes!
    sys_prompt = robodojo_system_prompt(allow_return_act=allow_return_act, zero_human_notes=zero_human_notes)

    # S_t: persistent memory notes + compact summaries for older rounds (< t - RECENT_WINDOW_ROUNDS)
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

    # R_t: recent rounds full receipts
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

    occ = detect_occupied_arms(robot_state)
    rem_ctrl = int(remaining_controls)
    rem_dec = int(remaining_decisions)
    state_block: dict[str, Any] = {
        "instruction": instruction,
        "round": round_index,
        "remaining_controls": rem_ctrl,
        "remaining_decisions": rem_dec,
        "left_tcp_xyz_mm": robot_state.get("left_tcp_xyz_mm"),
        "right_tcp_xyz_mm": robot_state.get("right_tcp_xyz_mm"),
        "left_gripper": robot_state.get("left_gripper"),
        "right_gripper": robot_state.get("right_gripper"),
        "left_arm_holding_object": occ["left"],
        "right_arm_holding_object": occ["right"],
        "qpos_14d_rad": [round(float(x), 3) for x in robot_state.get("qpos_14d", [0.0] * 14)],
    }
    if rem_dec <= 4 or rem_ctrl <= 140:
        state_block["budget_warning"] = (
            f"LOW_BUDGET_WARNING: remaining_controls={rem_ctrl}, remaining_decisions={rem_dec}. "
            "If manipulation subgoals are satisfied and final state does not require holding/contact, "
            "immediately call recover_home(arms='both', open_grippers=true) (~65 controls) before step_lim expires."
        )

    # Assemble ordered images: pinned step=0 initial head view (if scrolled out / post-cutpoint) + last 3 steps + <=2 2x zoom crops
    ordered_imgs: list[np.ndarray] = []
    image_labels: list[str] = []
    window_frames = recent_step_frames[-RECENT_IMAGE_STEPS:]
    window_steps = {int(sn) for sn, _ in window_frames}
    if (
        initial_step0_cams is not None
        and 0 not in window_steps
        and "cam_head" in initial_step0_cams
        and initial_step0_cams["cam_head"] is not None
    ):
        ordered_imgs.append(initial_step0_cams["cam_head"])
        image_labels.append("step_0_cam_head_INIT")

    for idx_f, (step_num, cam_dict) in enumerate(window_frames):
        is_latest = idx_f == len(window_frames) - 1
        cams_to_add = ("cam_head", "cam_left_wrist", "cam_right_wrist") if is_latest else ("cam_head",)
        for cn in cams_to_add:
            if cn in cam_dict and cam_dict[cn] is not None:
                ordered_imgs.append(cam_dict[cn])
                image_labels.append(f"step_{step_num}_{cn}{'_LIVE' if is_latest else '_HIST'}")

    for crop_idx, cinfo in enumerate(active_zoom_crops[-MAX_ZOOM_CROPS:]):
        if cinfo.get("image") is not None:
            ordered_imgs.append(cinfo["image"])
            image_labels.append(f"zoom2x_{crop_idx}_{cinfo.get('label', 'target')}")

    user_payload = {
        "state": state_block,
        "S_t_memory_notes": memory_notes[-20:],
        "S_t_history_summary": older_summaries[-24:],
        "F_t_failure_ledger": failure_ledger[-16:],
        "R_t_recent_rounds": recent_records,
        "attached_images_in_order": image_labels,
    }
    user_prompt = json.dumps(user_payload, ensure_ascii=False, indent=1)
    return sys_prompt, user_prompt, ordered_imgs, image_labels
