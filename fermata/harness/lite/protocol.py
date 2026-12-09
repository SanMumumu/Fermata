"""lite harness LiteHarness [S_t; F_t; R_t] protocol:
- Hierarchical deterministic memory:
    S_t (history_summary): 1-line compact summaries for rounds < t-2 (old images dropped)
    F_t (failure_ledger): explicit ledger of ALL failed/rejected/zero-progress actions & stalled S1 bursts
    R_t (recent_window): full receipts/calls for rounds [t-2 .. t-1] + <=7 RGB images (current 3 cams + <=2 prev head + <=2 1.8x zoom crops)
- Adds press_3d(arm, xyz_mm, press_depth_mm=18, approach='top'|'front') & return_act('table_repaired'|'pregrasp_stage')
- Enforces 1 short intent sentence + single world-changing physical action per round.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from fermata.harness.lite.ground import CAMERAS, sanitize_phrase_lite
from fermata.harness.lite.handoff import VALID_HANDOFF_MODES_LITE

VALID_ARMS = ("left", "right")
VALID_GRIPPER_STATES = ("open", "close")
VALID_APPROACHES = ("top", "front")
MAX_CALLS_PER_ROUND = 2
MAX_MOVE_MM = 250.0
RECENT_WINDOW_ROUNDS = 2
ARM_HOLDING_APERTURE_MIN = 0.06
ARM_HOLDING_APERTURE_MAX = 0.88


def detect_occupied_arms_lite(robot_state: dict[str, Any]) -> dict[str, bool]:
    """Return whether each arm currently holds an object based on public gripper aperture (0.06 < ap < 0.88)."""
    l_ap = float(robot_state.get("left_gripper_aperture", 1.0))
    r_ap = float(robot_state.get("right_gripper_aperture", 1.0))
    return {
        "left": bool(ARM_HOLDING_APERTURE_MIN < l_ap < ARM_HOLDING_APERTURE_MAX),
        "right": bool(ARM_HOLDING_APERTURE_MIN < r_ap < ARM_HOLDING_APERTURE_MAX),
    }

PHYSICAL_TOOLS_LITE = frozenset({"press_3d", "grasp_3d", "place_3d", "nudge_3d", "move", "move_to", "gripper", "return_act"})

BASE_TOOLS_LITE = (
    "observe",
    "ground",
    "press_3d",
    "grasp_3d",
    "place_3d",
    "nudge_3d",
    "move",
    "move_to",
    "gripper",
    "verify",
)


def allowed_tools_lite(allow_return_act: bool = True) -> tuple[str, ...]:
    return BASE_TOOLS_LITE + (("return_act",) if allow_return_act else ())


def generic_system_prompt_lite(allow_return_act: bool = True) -> str:
    return_doc = (
        "- return_act(handoff_mode='direct_keep'|'table_repaired'|'pregrasp_stage', arm='left'|'right'|null, xyz_mm=[x,y,z]|null): "
        "Hand back to System 1 ACT. Use 'direct_keep' on round 0 ONLY when the robot is ALREADY making normal task progress / smoothly carrying without deadlock (0-step zero-perturbation continuation). "
        "Use 'table_repaired' AFTER repairing a stall so objects rest stably on the table; 'pregrasp_stage' to position an open arm 100 mm above xyz_mm. NEVER drop a held object!\n"
        if allow_return_act
        else ""
    )
    return (
        "You are a precision bimanual robot recovery agent controlling an ALOHA-Agilex robot under LiteHarness.\n"
        "You receive live RGB views (head, left, right), up to 2 recent head frames, up to 2 zoomed 1.8x ground crops "
        "(cyan '+' = center, yellow '+' = top-center), measured proprioception in mm, and hierarchical memory [S_t; F_t; R_t].\n"
        "Strict rules:\n"
        "- World coordinates are in millimeters [x, y, z]: +x right, +y forward, +z up; table z ~ 740 mm.\n"
        "- OCCUPIED-ARM GUARD: If left_arm_holding_object=true or right_arm_holding_object=true (0.06 < aperture < 0.88), NEVER call grasp_3d, press_3d, nudge_3d, or gripper(open) on that holding arm (it would open jaws and drop the held object)! Use place_3d(arm, dest_xyz_mm), move/move_to, the other free arm, or return_act.\n"
        "- NEVER repeat any failed, rejected, or zero-progress call listed in F_t (failure_ledger)! Always change arm, coordinates, approach, or tool.\n"
        "- Output STRICT compact JSON: 'reasoning' MUST be 1 ultra-concise intent sentence (<= 20 words, NO chain-of-thought) and 'calls' MUST contain 1 single tool call (a physical action immediately ends the round to refresh live images).\n"
        "- For buttons/alarm clocks/switches/staplers: ground() whole object first, inspect top_center_xyz_mm / zoom crop, then call press_3d(arm, xyz_mm, press_depth_mm=18, approach='top'|'front').\n"
        "- For pick-and-place: ground() whole objects, inspect mid_height_z_mm & top_z_mm, pair grasp_3d() with place_3d(arm, dest_xyz_mm, clearance_mm=120, release=true).\n\n"
        "Allowed tools:\n"
        "- observe(): refresh views and proprioception.\n"
        "- ground(queries=['obj1', ...]): 3D Visual Hull / tabletop grounding returning top_z_mm, mid_height_z_mm, top_center_xyz_mm + 1.8x zoom crop.\n"
        "- press_3d(arm='left'|'right', xyz_mm=[x,y,z], press_depth_mm=18, approach='top'|'front'): closed-finger hover -> align -> press through travel stroke -> settle -> retract.\n"
        "- grasp_3d(arm='left'|'right', xyz_mm=[x,y,z], approach='top'|'front', rpy_deg=null, lift_mm=60): pick object targeting fingertip TCP.\n"
        "- place_3d(arm='left'|'right', dest_xyz_mm=[x,y,z], clearance_mm=120, approach='top'|'front', release=true): safe lift -> transit -> descend -> open -> retract.\n"
        "- nudge_3d(arm='left'|'right', start_xyz_mm=[x,y,z], delta_mm=[dx,dy,dz], approach='top'|'front'): push/slide/open primitive.\n"
        "- move(arm='left'|'right', delta_mm=[dx,dy,dz], rot_deg=[rx,ry,rz]): relative EE motion with IK fallback.\n"
        "- move_to(arm='left'|'right', xyz_mm=[x,y,z], rpy_deg=[r,p,y]|null): absolute EE motion with IK fallback.\n"
        "- gripper(arm='left'|'right', state='open'|'close'): open or close gripper.\n"
        "- verify(): measure physical changes since previous round.\n"
        f"{return_doc}"
    )


def compact_receipt_lite(receipt: dict[str, Any]) -> dict[str, Any]:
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
        "aperture_before",
        "aperture_after",
        "aperture_after_lift",
        "aperture_after_release",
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


def summarize_round_one_line_lite(round_idx: int, calls: list[dict[str, Any]], receipts: list[dict[str, Any]]) -> str:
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
        else:
            arm = c.get("arm", r.get("arm", ""))
            disp = r.get("ee_disp_mm")
            dstr = f" disp={disp}mm" if disp is not None else ""
            parts.append(f"{tool}({arm})->{st}{dstr}")
    if not parts and receipts:
        parts = [f"{r.get('tool')}->{r.get('status')}" for r in receipts]
    return f"r{round_idx}: " + "; ".join(parts)


def format_lite_harness_lite(
    instruction: str,
    robot_state: dict[str, Any],
    history_rounds: list[dict[str, Any]],
    failure_ledger: list[str],
    current_images: dict[str, np.ndarray],
    recent_head_images: list[tuple[int, np.ndarray]],
    zoom_crops: list[dict[str, Any]],
    *,
    allow_return_act: bool = True,
    round_index: int,
    remaining_controls: int,
    remaining_decisions: int,
    remaining_physical_actions: int,
    reentries_used: int = 0,
    max_reentries: int = 2,
) -> tuple[str, list[np.ndarray], str]:
    """Build deterministic LiteHarness [S_t; F_t; R_t] multimodal prompt with <= 7 images (hard cap <= 15)."""
    sys_prompt = generic_system_prompt_lite(allow_return_act=allow_return_act)

    # S_t: older rounds < round_index - RECENT_WINDOW_ROUNDS compressed to 1-line summaries
    cutoff = max(0, len(history_rounds) - RECENT_WINDOW_ROUNDS)
    s_t = [
        summarize_round_one_line_lite(int(hr["round"]), hr.get("calls") or [], hr.get("receipts") or [])
        for hr in history_rounds[:cutoff]
    ]
    # R_t: full compact recent window (last 2 rounds)
    r_t = [
        {
            "round": int(hr["round"]),
            "calls": hr.get("calls") or [],
            "receipts": [compact_receipt_lite(rc) for rc in (hr.get("receipts") or [])],
        }
        for hr in history_rounds[cutoff:]
    ]

    # Assemble strictly ordered image list (<= 7 images)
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

    occ = detect_occupied_arms_lite(robot_state)
    payload = {
        "instruction": instruction,
        "round": int(round_index),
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
    user_prompt = (
        "Attached images: " + ", ".join(img_desc) + ".\n"
        "LiteHarness [S_t; F_t; R_t] state (JSON):\n"
        + json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    )
    return sys_prompt, images, user_prompt


def parse_and_validate_decision_lite(raw_text: str, *, allow_return_act: bool = True) -> dict[str, Any]:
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
    if not isinstance(calls, list) or not (1 <= len(calls) <= 3):
        raise ValueError("'calls' must be a list of 1..3 tool objects")

    valid_set = set(allowed_tools_lite(allow_return_act))
    normalized_calls: list[dict[str, Any]] = []
    seen_physical = False

    for c in calls:
        if not isinstance(c, dict):
            raise ValueError("Each item in 'calls' must be a dict")
        tool = c.get("tool")
        if tool not in valid_set:
            raise ValueError(f"Unsupported or disallowed tool {tool!r}; allowed={sorted(valid_set)}")

        # Single world-changing physical action rule: ignore any trailing calls after first physical action
        if seen_physical:
            break

        nc: dict[str, Any] = {"tool": tool}
        if tool in ("observe", "verify"):
            pass
        elif tool == "return_act":
            hmode = c.get("handoff_mode") or "table_repaired"
            if hmode not in VALID_HANDOFF_MODES_LITE:
                raise ValueError(f"Invalid handoff_mode {hmode!r}; allowed={VALID_HANDOFF_MODES_LITE}")
            nc["handoff_mode"] = hmode
            if hmode == "pregrasp_stage":
                arm = c.get("arm")
                if arm in VALID_ARMS:
                    nc["arm"] = arm
                xyz = c.get("xyz_mm")
                if isinstance(xyz, (list, tuple)) and len(xyz) == 3:
                    nc["xyz_mm"] = [float(v) for v in xyz]
                app = c.get("approach")
                if app in VALID_APPROACHES:
                    nc["approach"] = app
            seen_physical = True
        elif tool == "ground":
            queries = c.get("queries")
            if not isinstance(queries, list) or not (1 <= len(queries) <= 4):
                raise ValueError("ground requires queries: list of 1..4 strings")
            nc["queries"] = [sanitize_phrase_lite(q) for q in queries]
        elif tool == "press_3d":
            arm = c.get("arm")
            if arm not in VALID_ARMS:
                raise ValueError(f"press_3d requires arm in {VALID_ARMS}")
            xyz = c.get("xyz_mm") or c.get("start_xyz_mm")
            if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
                raise ValueError("press_3d requires 3D xyz_mm")
            xyz_f = [float(v) for v in xyz]
            if not (-650.0 <= xyz_f[0] <= 650.0 and -550.0 <= xyz_f[1] <= 550.0 and 700.0 <= xyz_f[2] <= 1350.0):
                raise ValueError(f"press_3d xyz_mm outside workspace: {xyz_f}")
            depth = 18.0 if c.get("press_depth_mm") is None else float(c["press_depth_mm"])
            if not (5.0 <= depth <= 60.0):
                raise ValueError(f"press_depth_mm out of [5, 60]: {depth}")
            app = c.get("approach") or "top"
            if app not in VALID_APPROACHES:
                raise ValueError(f"press_3d approach must be in {VALID_APPROACHES}")
            nc.update(arm=arm, xyz_mm=xyz_f, press_depth_mm=depth, approach=app)
            seen_physical = True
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
            seen_physical = True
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
            seen_physical = True
        elif tool == "gripper":
            arm = c.get("arm")
            state = c.get("state")
            if arm not in VALID_ARMS or state not in VALID_GRIPPER_STATES:
                raise ValueError("gripper requires arm in left|right and state in open|close")
            nc.update(arm=arm, state=state)
            seen_physical = True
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
            seen_physical = True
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
            seen_physical = True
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
            seen_physical = True

        normalized_calls.append(nc)

    return {"reasoning": reasoning[:240], "calls": normalized_calls}


def canonical_decision_json_lite(decision: dict[str, Any], *, allow_return_act: bool = True) -> str:
    parsed = parse_and_validate_decision_lite(json.dumps(decision), allow_return_act=allow_return_act)
    return json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
