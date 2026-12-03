"""Harness v2.2 shared teacher/student protocol: adds place_3d and restricts return_act strictly to table_repaired."""

from __future__ import annotations

import json
from typing import Any

from rua_dualmode.harness.v2_2.ground import CAMERAS, sanitize_phrase_v22
from rua_dualmode.harness.v2_2.handoff import VALID_HANDOFF_MODES_V22

VALID_ARMS = ("left", "right")
VALID_GRIPPER_STATES = ("open", "close")
VALID_APPROACHES = ("top", "front")
MAX_CALLS_PER_ROUND = 3
MAX_MOVE_MM = 250.0
MAX_RECEIPTS_IN_CONTEXT = 6
MAX_PROGRAMS_IN_CONTEXT = 4

BASE_TOOLS_V22 = (
    "observe",
    "ground",
    "locate",
    "move",
    "move_to",
    "gripper",
    "grasp_3d",
    "place_3d",
    "nudge_3d",
    "verify",
)


def allowed_tools_v22(allow_return_act: bool = True, *, allow_locate: bool = True) -> tuple[str, ...]:
    base = BASE_TOOLS_V22 if allow_locate else tuple(t for t in BASE_TOOLS_V22 if t != "locate")
    return base + (("return_act",) if allow_return_act else ())


def decision_schema_v22(allow_return_act: bool = True, *, allow_locate: bool = True) -> dict[str, Any]:
    """Strict JSON schema enforced identically for the teacher and 4B Code LoRA-50 student."""
    tools = list(allowed_tools_v22(allow_return_act, allow_locate=allow_locate))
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
            "dest_xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "rpy_deg": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
            "state": {"type": ["string", "null"], "enum": ["open", "close", None]},
            "approach": {"type": ["string", "null"], "enum": ["top", "front", None]},
            "lift_mm": {"type": ["number", "null"]},
            "clearance_mm": {"type": ["number", "null"]},
            "release": {"type": ["boolean", "null"]},
            "handoff_mode": {"type": ["string", "null"], "enum": list(VALID_HANDOFF_MODES_V22) + [None]},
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
            "dest_xyz_mm",
            "rpy_deg",
            "state",
            "approach",
            "lift_mm",
            "clearance_mm",
            "release",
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


def generic_system_prompt_v22(allow_return_act: bool = True, *, allow_locate: bool = True) -> str:
    """Identical task agnostic system prompt for both the teacher and 4B Code LoRA-50 student."""
    if allow_return_act and not allow_locate:
        return_doc = (
            "- return_act(handoff_mode='table_repaired'): CALL PROMPTLY once you have cleared the occlusion/jam/misalignment "
            "and ALL objects rest stably on the table/container with both grippers clear (NEVER while holding an object in mid-air!); "
            "resets both arms cleanly to home_qpos so StarVLA ACT completes the task fast.\n"
        )
        goal_line = (
            "Goal: recover the stalled bimanual robot quickly using ground() + 3D primitives (grasp_3d, place_3d, nudge_3d, move). "
            "If 1-2 primitives directly complete the task (e.g., nudge_3d press/push or grasp_3d -> place_3d), finish it directly; "
            "otherwise, as soon as the tabletop occlusion, jam, or pose error is repaired and both grippers are clear on the table, "
            "call return_act(handoff_mode='table_repaired') instead of repeating ineffective actions."
        )
    else:
        return_doc = (
            "- return_act(handoff_mode='table_repaired'): ONLY when ALL objects rest stably on the table/container "
            "(NEVER while holding an object in mid-air!) and the jam/occlusion/pose error is fixed; resets both arms cleanly to home_qpos for ACT.\n"
            if allow_return_act
            else ""
        )
        goal_line = (
            "Goal: recover the stalled bimanual robot using closed-loop grounding and 3D primitives (grasp_3d, place_3d, nudge_3d, move) "
            "until the task physically succeeds. Complete any started grasp-and-place subtask yourself via grasp_3d -> place_3d; "
            "call return_act(handoff_mode='table_repaired') ONLY if all objects are stably resting on the table and you want ACT to run cleanly from home."
            if allow_return_act
            else "Goal: take continuous closed-loop control using grounding and 3D primitives until the task physically succeeds."
        )
    locate_doc = (
        "- locate(pixels={'head_camera':[x,y], 'left_camera':[x,y], 'right_camera':null}): triangulate >=2 views.\n"
        if allow_locate
        else ""
    )
    return (
        "You are a bimanual robot manipulation recovery agent controlling a dual-arm ALOHA-Agilex robot.\n"
        "You receive ONLY three 224x224 RGB images (head_camera, left_camera, right_camera), "
        "measured robot proprioception (EE/TCP world poses in mm, gripper apertures in [0,1]), "
        "the task instruction, and recent tool receipts.\n"
        f"{goal_line}\n\n"
        "Coordinate frame & manipulation rules:\n"
        "- World coordinates are in millimeters [x, y, z]: +x right, +y forward (away from robot), +z up; nominal table height is ~740 mm.\n"
        "- ALWAYS query whole physical objects first (e.g., 'microwave', 'mug', 'bottle', 'can', 'pot', 'basket', 'shoe', 'bell', 'stand', 'block') "
        "rather than tiny sub-parts. ground() returns up to 3 left-to-right instances with 3D bbox (world_xyz_mm, min_xyz_mm, max_xyz_mm, extent_mm, top_z_mm, pose_hint). "
        "If an arm occludes the target in head_camera, retract that arm ~100 mm clear first, then re-ground.\n"
        "- For pick-and-place recovery: ALWAYS pair grasp_3d() with place_3d(arm, dest_xyz_mm, clearance_mm=120, release=true)! "
        "Never drop an object from high up with move_to+open, and NEVER hand off while holding an object in mid-air.\n"
        "- grasp_3d() and place_3d() target the fingertip TCP directly and automatically handle clearance lift, 45-deg tilted-front IK fallback, and safe retract.\n\n"
        "Allowed tools (respond strictly as compact JSON with keys 'reasoning' and 'calls', 1-3 calls/round):\n"
        "- observe(): refresh the 3 RGB views and measured robot state.\n"
        "- ground(queries=['obj1', ...]): multi-instance 3D Visual Hull / tabletop-plane grounding (1-4 short whole-object phrases).\n"
        f"{locate_doc}"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front', rpy_deg=null, lift_mm=60): pick object targeting fingertip TCP.\n"
        "- place_3d(arm='left'|'right', dest_xyz_mm=[x,y,z], clearance_mm=120, approach='top'|'front', release=true): safe lift -> transit above dest -> descend -> open -> retract.\n"
        "- nudge_3d(arm='left'|'right', start_xyz_mm=[x,y,z], delta_mm=[dx,dy,dz], approach='top'|'front'): push/nudge/press primitive.\n"
        "- move(arm='left'|'right', delta_mm=[dx,dy,dz], rot_deg=[rx,ry,rz]): relative EE motion with IK fallback.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z], rpy_deg=[r,p,y]|null): absolute EE motion with IK fallback.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close the gripper and settle.\n"
        "- verify(): measure physical changes since previous round.\n"
        f"{return_doc}"
    )


def compact_receipt_v22(receipt: dict[str, Any]) -> dict[str, Any]:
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
        "aperture_after_release",
        "grasp_confirmed_nonzero_aperture",
        "released",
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


def format_bounded_prompt_v22(
    instruction: str,
    robot_state: dict[str, Any],
    receipts: list[dict[str, Any]],
    programs: list[dict[str, Any]],
    *,
    allow_return_act: bool = True,
    allow_locate: bool = True,
    round_index: int,
    remaining_controls: int,
    remaining_decisions: int,
    remaining_physical_actions: int,
    max_receipts: int = MAX_RECEIPTS_IN_CONTEXT,
    max_programs: int = MAX_PROGRAMS_IN_CONTEXT,
) -> tuple[str, str]:
    sys_prompt = generic_system_prompt_v22(allow_return_act=allow_return_act, allow_locate=allow_locate)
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
        "recent_receipts": [compact_receipt_v22(r) for r in receipts[-max_receipts:]],
    }
    user_prompt = (
        "Attached images order: [0] head_camera (224x224), [1] left_camera (224x224), [2] right_camera (224x224).\n"
        "Current state & bounded history (JSON):\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return sys_prompt, user_prompt


def parse_and_validate_decision_v22(
    raw_text: str, *, allow_return_act: bool = True, allow_locate: bool = True
) -> dict[str, Any]:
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

    valid_set = set(allowed_tools_v22(allow_return_act, allow_locate=allow_locate))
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
            if hmode not in VALID_HANDOFF_MODES_V22:
                raise ValueError(
                    f"Invalid handoff_mode {hmode!r}; only 'table_repaired' is permitted in v2.2"
                )
            nc["handoff_mode"] = "table_repaired"
        elif tool == "ground":
            queries = c.get("queries")
            if not isinstance(queries, list) or not (1 <= len(queries) <= 4):
                raise ValueError("ground requires queries: list of 1..4 strings")
            nc["queries"] = [sanitize_phrase_v22(q) for q in queries]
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
                raise ValueError(f"grasp_3d xyz_mm outside workspace: {xyz_f}")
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
        elif tool == "place_3d":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"place_3d requires arm in {VALID_ARMS}")
            dxyz = c.get("dest_xyz_mm") or c.get("xyz_mm")
            if not isinstance(dxyz, (list, tuple)) or len(dxyz) != 3:
                raise ValueError("place_3d requires 3D dest_xyz_mm")
            dxyz_f = [float(v) for v in dxyz]
            if not (-650.0 <= dxyz_f[0] <= 650.0 and -550.0 <= dxyz_f[1] <= 550.0 and 700.0 <= dxyz_f[2] <= 1350.0):
                raise ValueError(f"place_3d dest_xyz_mm outside workspace: {dxyz_f}")
            clearance = 120.0 if c.get("clearance_mm") is None else float(c["clearance_mm"])
            if not (50.0 <= clearance <= 250.0):
                raise ValueError(f"place_3d clearance_mm out of [50, 250]: {clearance}")
            app = c.get("approach") or "top"
            if app not in VALID_APPROACHES:
                raise ValueError(f"place_3d approach must be in {VALID_APPROACHES}")
            rel = True if c.get("release") is None else bool(c["release"])
            nc.update(arm=arm, dest_xyz_mm=dxyz_f, clearance_mm=clearance, approach=app, release=rel)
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

    return {"reasoning": reasoning[:450], "calls": normalized_calls}


def canonical_decision_json_v22(
    decision: dict[str, Any], *, allow_return_act: bool = True, allow_locate: bool = True
) -> str:
    """Compact canonical JSON string used identically for SFT targets and student evaluation."""
    parsed = parse_and_validate_decision_v22(
        json.dumps(decision), allow_return_act=allow_return_act, allow_locate=allow_locate
    )
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
