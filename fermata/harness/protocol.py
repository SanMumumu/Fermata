"""Task agnostic, zero-privilege shared protocol core (multi-instance ground, grasp_3d, nudge_3d, canonical return_act)."""

from __future__ import annotations

import json
import re
from typing import Any

from fermata.harness.ground import CAMERAS, sanitize_phrase_core
from fermata.harness.handoff import VALID_HANDOFF_MODES

VALID_ARMS = ("left", "right")
VALID_GRIPPER_STATES = ("open", "close")
VALID_APPROACHES = ("top", "front")
MAX_CALLS_PER_ROUND = 3
MAX_MOVE_MM = 250.0
MAX_RECEIPTS_IN_CONTEXT = 6
MAX_PROGRAMS_IN_CONTEXT = 4

BASE_TOOLS_CORE = ("observe", "ground", "locate", "move", "move_to", "gripper", "grasp_3d", "nudge_3d", "verify")


def allowed_tools_core(allow_return_act: bool) -> tuple[str, ...]:
    return BASE_TOOLS_CORE + (("return_act",) if allow_return_act else ())


def decision_schema_core(allow_return_act: bool) -> dict[str, Any]:
    """Strict JSON schema for the teacher and student validation under core harness."""
    tools = list(allowed_tools_core(allow_return_act))
    call_schema = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": tools},
            "queries": {
                "type": ["array", "null"],
                "items": {"type": "string"},
                "minItems": 1,
                "maxItems": 4,
            },
            "pixels": {
                "type": ["object", "null"],
                "properties": {
                    "head_camera": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    "left_camera": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                    "right_camera": {"type": ["array", "null"], "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
                },
                "required": ["head_camera", "left_camera", "right_camera"],
                "additionalProperties": False,
            },
            "arm": {"type": ["string", "null"], "enum": ["left", "right", None]},
            "delta_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "rot_deg": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "start_xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "rpy_deg": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "state": {"type": ["string", "null"], "enum": ["open", "close", None]},
            "approach": {"type": ["string", "null"], "enum": ["top", "front", None]},
            "lift_mm": {"type": ["number", "null"]},
            "handoff_mode": {"type": ["string", "null"], "enum": list(VALID_HANDOFF_MODES) + [None]},
        },
        "required": [
            "tool",
            "queries",
            "pixels",
            "arm",
            "delta_mm",
            "rot_deg",
            "xyz_mm",
            "start_xyz_mm",
            "rpy_deg",
            "state",
            "approach",
            "lift_mm",
            "handoff_mode",
        ],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "calls": {
                "type": "array",
                "items": call_schema,
                "minItems": 1,
                "maxItems": MAX_CALLS_PER_ROUND,
            },
        },
        "required": ["reasoning", "calls"],
        "additionalProperties": False,
    }


def generic_system_prompt_core(allow_return_act: bool, *, mode_hint: str = "complete") -> str:
    return_doc = (
        "- return_act(handoff_mode='table_repaired'|'pregrasp_aligned'|'in_hand_lifted', arm='left'|'right'|null, xyz_mm=[x,y,z]|null): "
        "reset arms to a canonical visual manifold before handing control back to the vision-only ACT policy.\n"
        "  * Choose 'table_repaired' after clearing a jam/unblocking/re-centering objects so both arms return cleanly to home_qpos.\n"
        "  * Choose 'pregrasp_aligned' (with arm and target xyz_mm) to park the active arm cleanly above the target while resetting the idle arm home.\n"
        "  * Choose 'in_hand_lifted' (with arm) after confirming a firm grasp (nonzero gripper aperture) to lift centrally while keeping jaws closed.\n"
        if allow_return_act
        else ""
    )
    if allow_return_act and mode_hint == "short_handoff":
        goal_line = (
            "Goal: execute focused physical recovery (up to 8 physical actions; perception calls like observe/ground do not spend physical budget) "
            "to fix the stall/misalignment or complete a hard grasp, then call return_act(handoff_mode=...) so the VLA policy cleanly finishes."
        )
    elif allow_return_act:
        goal_line = (
            "Goal: recover using visual grounding, 3D primitives (grasp_3d, nudge_3d), and verification until task success "
            "or call return_act(handoff_mode=...) once aligned."
        )
    else:
        goal_line = (
            "Goal: take continuous closed-loop control using visual grounding, 3D grasp/nudge primitives, and verification "
            "until the task physically succeeds. You cannot hand off to VLA in this mode."
        )

    return (
        "You are a bimanual robot manipulation recovery agent controlling a dual-arm ALOHA-Agilex robot.\n"
        "You receive ONLY three 224x224 RGB images (head_camera, left_camera, right_camera), "
        "measured robot proprioception (EE/TCP world poses in mm, gripper apertures in [0,1]), "
        "the task instruction, and recent tool receipts.\n"
        f"{goal_line}\n\n"
        "Coordinate frame & geometry rules:\n"
        "- World coordinates are in millimeters [x, y, z]: +x right, +y forward (away from robot), +z up; nominal table height is ~740 mm.\n"
        "- Grounding best practice: ALWAYS query whole physical objects first (e.g., 'microwave', 'mug', 'bottle', 'shoe', 'basket', 'alarm clock', 'rack') "
        "rather than tiny sub-parts. ground() returns up to 3 left-to-right instances per query with full 3D bounding boxes "
        "(world_xyz_mm, min_xyz_mm, max_xyz_mm, extent_mm, top_z_mm, pose_hint). Infer local manipulation points (handles, door edges, rims, buttons) "
        "directly from the object's 3D min/max bbox extrema and RGB appearance. (If a part query misses, ground() automatically retries the parent noun and sets fallback_from_part=true. "
        "If an arm heavily occludes the target in head_camera causing not_detected or low_confidence_fallback, retract that arm ~80-120 mm clear and re-ground.)\n"
        "- Prefer grasp_3d() for picking objects (targets fingertip TCP directly, handles pre-approach, descent, close, lift, nonzero-aperture grasp verification, "
        "and automatic 45-deg tilted-front IK fallback if vertical top grasp is unreachable) and nudge_3d() for pushing/re-centering/tipping objects.\n"
        "- move()/move_to() automatically perform multi-candidate IK fallback if the exact wrist pose is unreachable.\n\n"
        "Allowed tools (respond strictly as JSON matching schema with keys 'reasoning' and 'calls', 1-3 calls/round; set unused fields to null):\n"
        "- observe(): refresh the 3 RGB views and measured robot state.\n"
        "- ground(queries=['obj1', ...]): multi-instance 3D Visual Hull visual grounding (1-4 short physical object phrases).\n"
        "- locate(pixels={'head_camera':[x,y], 'left_camera':[x,y], 'right_camera':null}): triangulate >=2 views.\n"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front', rpy_deg=null, lift_mm=60): 3D pick primitive targeting fingertip TCP.\n"
        "- nudge_3d(arm='left'|'right', start_xyz_mm=[x,y,z], delta_mm=[dx,dy,dz], approach='top'|'front'): 3D push/nudge primitive.\n"
        "- move(arm='left'|'right', delta_mm=[dx,dy,dz], rot_deg=[rx,ry,rz]): relative EE motion with IK fallback.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z], rpy_deg=[r,p,y]|null): absolute EE motion with IK fallback.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close the gripper and settle.\n"
        "- verify(): measure physical changes since previous round.\n"
        f"{return_doc}"
    )


def compact_receipt_core(receipt: dict[str, Any]) -> dict[str, Any]:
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
        "aperture_before",
        "aperture_after",
        "aperture_after_lift",
        "grasp_confirmed_nonzero_aperture",
        "world_xyz_mm",
        "rel_left_mm",
        "rel_right_mm",
        "verify_delta",
        "handoff_spec",
    ):
        if k in receipt and receipt[k] is not None:
            out[k] = receipt[k]
    if "targets" in receipt and isinstance(receipt["targets"], dict):
        compact_targets = {}
        for q, info in receipt["targets"].items():
            insts = []
            for inst in (info.get("instances") or [])[:3]:
                ci = {
                    "id": inst.get("instance_id"),
                    "status": inst.get("status"),
                    "score": inst.get("score"),
                }
                for fk in (
                    "world_xyz_mm",
                    "min_xyz_mm",
                    "max_xyz_mm",
                    "extent_mm",
                    "top_z_mm",
                    "pose_hint",
                    "rel_left_mm",
                    "rel_right_mm",
                ):
                    if fk in inst and inst[fk] is not None:
                        ci[fk] = inst[fk]
                insts.append(ci)
            t_out: dict[str, Any] = {"status": info.get("status"), "instances": insts}
            if info.get("fallback_from_part"):
                t_out["fallback_from_part"] = True
                t_out["parent_query"] = info.get("parent_query")
            compact_targets[q] = t_out
        out["targets"] = compact_targets
    return out


def format_bounded_prompt_core(
    instruction: str,
    robot_state: dict[str, Any],
    receipts: list[dict[str, Any]],
    programs: list[dict[str, Any]],
    *,
    allow_return_act: bool,
    round_index: int,
    remaining_controls: int,
    remaining_decisions: int,
    remaining_physical_actions: int,
    mode_hint: str = "complete",
    max_receipts: int = MAX_RECEIPTS_IN_CONTEXT,
    max_programs: int = MAX_PROGRAMS_IN_CONTEXT,
) -> tuple[str, str]:
    sys_prompt = generic_system_prompt_core(allow_return_act, mode_hint=mode_hint)
    payload = {
        "instruction": instruction,
        "round": round_index,
        "remaining_native_controls": remaining_controls,
        "remaining_decisions": remaining_decisions,
        "remaining_physical_actions": remaining_physical_actions,
        "robot": {
            "left_ee_xyz_mm": robot_state["left_ee_xyz_mm"],
            "left_tcp_xyz_mm": robot_state.get("left_tcp_xyz_mm"),
            "left_ee_rpy_deg": robot_state["left_ee_rpy_deg"],
            "left_gripper_aperture": robot_state["left_gripper_aperture"],
            "right_ee_xyz_mm": robot_state["right_ee_xyz_mm"],
            "right_tcp_xyz_mm": robot_state.get("right_tcp_xyz_mm"),
            "right_ee_rpy_deg": robot_state["right_ee_rpy_deg"],
            "right_gripper_aperture": robot_state["right_gripper_aperture"],
        },
        "recent_programs": programs[-max_programs:],
        "recent_receipts": [compact_receipt_core(r) for r in receipts[-max_receipts:]],
    }
    user_prompt = (
        "Attached images order: [0] head_camera (224x224), [1] left_camera (224x224), [2] right_camera (224x224).\n"
        "Current state & bounded history (JSON):\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return sys_prompt, user_prompt


def parse_and_validate_decision_core(raw_text: str, *, allow_return_act: bool) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        s, e = text.find("{"), text.rfind("}")
        if 0 <= s < e:
            obj = json.loads(text[s : e + 1])
        else:
            raise ValueError("Response is not valid JSON object")

    if not isinstance(obj, dict):
        raise ValueError("Decision root must be a JSON object")
    reasoning = str(obj.get("reasoning", "")).strip()
    calls = obj.get("calls")
    if not isinstance(calls, list) or not (1 <= len(calls) <= MAX_CALLS_PER_ROUND):
        raise ValueError(f"'calls' must be a list of 1..{MAX_CALLS_PER_ROUND} tool objects")

    valid_set = set(allowed_tools_core(allow_return_act))
    normalized_calls: list[dict[str, Any]] = []
    for c in calls:
        if not isinstance(c, dict):
            raise ValueError("Each item in 'calls' must be a dict")
        tool = c.get("tool")
        if tool not in valid_set:
            raise ValueError(f"Unsupported or disallowed tool {tool!r}; allowed={sorted(valid_set)}")

        nc: dict[str, Any] = {"tool": tool}
        if tool in ("observe", "verify"):
            pass
        elif tool == "return_act":
            hmode = c.get("handoff_mode") or "table_repaired"
            if hmode not in VALID_HANDOFF_MODES:
                raise ValueError(f"Invalid handoff_mode: {hmode!r}")
            nc["handoff_mode"] = hmode
            if c.get("arm") in VALID_ARMS:
                nc["arm"] = c["arm"]
            if isinstance(c.get("xyz_mm"), (list, tuple)) and len(c["xyz_mm"]) == 3:
                nc["xyz_mm"] = [float(v) for v in c["xyz_mm"]]
        elif tool == "ground":
            queries = c.get("queries")
            if not isinstance(queries, list) or not (1 <= len(queries) <= 4):
                raise ValueError("ground requires queries: list of 1..4 strings")
            nc["queries"] = [sanitize_phrase_core(q) for q in queries]
        elif tool == "locate":
            pixels = c.get("pixels")
            if not isinstance(pixels, dict):
                raise ValueError("locate requires pixels dict")
            clean_px: dict[str, list[int]] = {}
            for cam, pt in pixels.items():
                if pt is None:
                    continue
                if cam not in CAMERAS:
                    raise ValueError(f"Invalid camera in locate: {cam!r}")
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ValueError(f"Invalid pixel coordinate for {cam}: {pt!r}")
                x, y = int(round(pt[0])), int(round(pt[1]))
                if not (0 <= x < 224 and 0 <= y < 224):
                    raise ValueError(f"Pixel out of [0,223] range for {cam}: {[x, y]}")
                clean_px[cam] = [x, y]
            if len(clean_px) < 2:
                raise ValueError("locate requires >= 2 valid camera pixel coordinates")
            nc["pixels"] = clean_px
        elif tool == "move":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"move requires arm in {VALID_ARMS}")
            dmm = c.get("delta_mm")
            if not isinstance(dmm, (list, tuple)) or len(dmm) != 3:
                raise ValueError("move requires 3D delta_mm")
            dmm_f = [float(v) for v in dmm]
            if not all(-MAX_MOVE_MM <= v <= MAX_MOVE_MM for v in dmm_f):
                raise ValueError(f"delta_mm out of [-{MAX_MOVE_MM}, {MAX_MOVE_MM}]")
            rot = c.get("rot_deg")
            rot_f = [0.0, 0.0, 0.0] if rot is None else [float(v) for v in rot]
            if len(rot_f) != 3 or not all(-180.0 <= v <= 180.0 for v in rot_f):
                raise ValueError("rot_deg must be 3 numbers in [-180, 180]")
            nc.update(arm=arm, delta_mm=dmm_f, rot_deg=rot_f)
        elif tool == "move_to":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"move_to requires arm in {VALID_ARMS}")
            xyz = c.get("xyz_mm")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                raise ValueError("move_to requires 3D xyz_mm")
            xyz_f = [float(v) for v in xyz]
            if not (-800.0 <= xyz_f[0] <= 800.0 and -800.0 <= xyz_f[1] <= 800.0 and 500.0 <= xyz_f[2] <= 1500.0):
                raise ValueError(f"xyz_mm outside safe workspace bounds: {xyz_f}")
            rpy = c.get("rpy_deg")
            rpy_f = None if rpy is None else [float(v) for v in rpy]
            if rpy_f is not None and (len(rpy_f) != 3 or not all(-180.0 <= v <= 180.0 for v in rpy_f)):
                raise ValueError("rpy_deg must be null or 3 numbers in [-180, 180]")
            nc.update(arm=arm, xyz_mm=xyz_f, rpy_deg=rpy_f)
        elif tool == "gripper":
            arm = c.get("arm")
            state = c.get("state")
            if arm not in VALID_ARMS or state not in VALID_GRIPPER_STATES:
                raise ValueError("gripper requires arm in left|right and state in open|close")
            nc.update(arm=arm, state=state)
        elif tool == "grasp_3d":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"grasp_3d requires arm in {VALID_ARMS}")
            xyz = c.get("xyz_mm")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                raise ValueError("grasp_3d requires 3D xyz_mm")
            xyz_f = [float(v) for v in xyz]
            if not (-650.0 <= xyz_f[0] <= 650.0 and -550.0 <= xyz_f[1] <= 550.0 and 700.0 <= xyz_f[2] <= 1350.0):
                raise ValueError(f"grasp_3d xyz_mm outside tabletop workspace: {xyz_f}")
            app = c.get("approach") or "top"
            if app not in VALID_APPROACHES:
                raise ValueError(f"grasp_3d approach must be in {VALID_APPROACHES}")
            rpy = c.get("rpy_deg")
            rpy_f = None if rpy is None else [float(v) for v in rpy]
            if rpy_f is not None and (len(rpy_f) != 3 or not all(-180.0 <= v <= 180.0 for v in rpy_f)):
                raise ValueError("rpy_deg must be null or 3 numbers in [-180, 180]")
            lift = 60.0 if c.get("lift_mm") is None else float(c["lift_mm"])
            if not (0.0 <= lift <= 200.0):
                raise ValueError(f"lift_mm out of [0, 200]: {lift}")
            nc.update(arm=arm, xyz_mm=xyz_f, approach=app, rpy_deg=rpy_f, lift_mm=lift)
        elif tool == "nudge_3d":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"nudge_3d requires arm in {VALID_ARMS}")
            sxyz = c.get("start_xyz_mm") or c.get("xyz_mm")
            dmm = c.get("delta_mm")
            if not isinstance(sxyz, (list, tuple)) or len(sxyz) != 3:
                raise ValueError("nudge_3d requires 3D start_xyz_mm")
            if not isinstance(dmm, (list, tuple)) or len(dmm) != 3:
                raise ValueError("nudge_3d requires 3D delta_mm")
            sxyz_f = [float(v) for v in sxyz]
            dmm_f = [float(v) for v in dmm]
            if not (-650.0 <= sxyz_f[0] <= 650.0 and -550.0 <= sxyz_f[1] <= 550.0 and 700.0 <= sxyz_f[2] <= 1350.0):
                raise ValueError(f"nudge_3d start_xyz_mm outside workspace: {sxyz_f}")
            if not all(-MAX_MOVE_MM <= v <= MAX_MOVE_MM for v in dmm_f):
                raise ValueError(f"nudge_3d delta_mm out of [-{MAX_MOVE_MM}, {MAX_MOVE_MM}]")
            app = c.get("approach") or "top"
            if app not in VALID_APPROACHES:
                raise ValueError(f"nudge_3d approach must be in {VALID_APPROACHES}")
            nc.update(arm=arm, start_xyz_mm=sxyz_f, delta_mm=dmm_f, approach=app)

        normalized_calls.append(nc)

    return {"reasoning": reasoning[:600], "calls": normalized_calls}
