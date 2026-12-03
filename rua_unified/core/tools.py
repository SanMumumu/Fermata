"""Unified 8-Tool Protocol Schema, Strict Validator, & Lossless Legacy Vault Canonicalizer.

All benchmarks (RoboTwin 2.0, RoboDojo Plan A/B, LIBERO-Pro, LIBERO-Plus) share the EXACT same 8 universal tools:
  1. ground        -- SAM3 open-vocab multi-view 3D localization + 1.8x local zoom crop
  2. inspect_wrist -- Universal wrist-camera close-up dual-viewpoint stereo triangulation (reads EmbodimentConfig)
  3. compute       -- Safe AST-whitelisted deterministic math / SE(3) pose / logic sandbox
  4. move_pose     -- Universal 6-DoF motion primitive (`mode='free'` transit or `mode='contact'` push/press/sweep)
  5. grasp_3d      -- Universal 3D grasp primitive
  6. place_3d      -- Universal 3D lift-transit-place primitive
  7. set_gripper   -- Universal gripper open/close control (enforcing Occupied-Arm Guard)
  8. handoff       -- Re-entrant handoff (`in_place_burst` | `canonical_home` | `direct_keep`) + idle-arm auto-open guard
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from rua_unified.embodiment import EmbodimentConfig

CANONICAL_TOOLS: tuple[str, ...] = (
    "ground",
    "inspect_wrist",
    "compute",
    "move_pose",
    "grasp_3d",
    "place_3d",
    "set_gripper",
    "handoff",
)

NON_PHYSICAL_CANONICAL_TOOLS: frozenset[str] = frozenset({"ground", "compute"})
PHYSICAL_CANONICAL_TOOLS: frozenset[str] = frozenset(
    {"inspect_wrist", "move_pose", "grasp_3d", "place_3d", "set_gripper", "handoff"}
)

VALID_MOVE_MODES = ("free", "contact")
VALID_APPROACHES = ("top", "front", "tilted")
VALID_GRIPPER_STATES = ("open", "close")
VALID_HANDOFF_MODES = ("in_place_burst", "canonical_home", "direct_keep")


def allowed_canonical_tools(*, allow_handoff: bool = True) -> tuple[str, ...]:
    if allow_handoff:
        return CANONICAL_TOOLS
    return tuple(t for t in CANONICAL_TOOLS if t != "handoff")


def unified_decision_schema(embodiment: EmbodimentConfig, *, allow_handoff: bool = True) -> dict[str, Any]:
    """Build strict JSON schema parameterized ONLY by objective hardware arms from EmbodimentConfig."""
    tools = list(allowed_canonical_tools(allow_handoff=allow_handoff))
    arm_enum: list[str | None] = list(embodiment.arms) + ["auto", None]
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["reasoning", "memory_note", "calls"],
        "properties": {
            "reasoning": {"type": "string"},
            "memory_note": {"type": "string"},
            "calls": {
                "type": "array",
                "minItems": 1,
                "maxItems": 2,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["tool"],
                    "properties": {
                        "tool": {"type": "string", "enum": tools},
                        "arm": {"type": ["string", "null"], "enum": arm_enum},
                        "queries": {"type": ["array", "null"], "items": {"type": "string"}},
                        "plane_z_mm": {"type": ["number", "null"]},
                        "code": {"type": ["string", "null"]},
                        "mode": {"type": ["string", "null"]},
                        "xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}},
                        "target_xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}},
                        "dest_xyz_mm": {"type": ["array", "null"], "items": {"type": "number"}},
                        "delta_mm": {"type": ["array", "null"], "items": {"type": "number"}},
                        "rpy_deg": {"type": ["array", "null"], "items": {"type": "number"}},
                        "approach": {"type": ["string", "null"], "enum": list(VALID_APPROACHES) + [None]},
                        "yaw_deg": {"type": ["number", "null"]},
                        "lift_mm": {"type": ["number", "null"]},
                        "clearance_mm": {"type": ["number", "null"]},
                        "press_depth_mm": {"type": ["number", "null"]},
                        "hover_dist_mm": {"type": ["number", "null"]},
                        "release": {"type": ["boolean", "null"]},
                        "state": {"type": ["string", "null"], "enum": list(VALID_GRIPPER_STATES) + [None]},
                        "burst_steps": {"type": ["integer", "null"]},
                    },
                },
            },
        },
    }


def _vec3(val: Any, name: str) -> list[float]:
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        raise ValueError(f"{name} must be a 3-element numeric list, got {val!r}")
    out = [round(float(x), 1) for x in val]
    if not all(np.isfinite(out)):
        raise ValueError(f"{name} has non-finite values: {out}")
    return out


def parse_and_validate_unified_decision(
    raw_text: str,
    embodiment: EmbodimentConfig,
    *,
    allow_handoff: bool = True,
) -> dict[str, Any]:
    """Strictly parse and validate model JSON output against the 8 universal tools & EmbodimentConfig."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = [ln for ln in text.splitlines() if not ln.strip().startswith("```")]
        text = "\n".join(lines).strip()
    s, e = text.find("{"), text.rfind("}")
    if s < 0 or e <= s:
        raise ValueError("No JSON object found in decision text")
    obj = json.loads(text[s : e + 1])
    if not isinstance(obj, dict):
        raise ValueError("Decision root must be a JSON object")

    calls = obj.get("calls")
    if not isinstance(calls, list) or not (1 <= len(calls) <= 2):
        raise ValueError(f"`calls` must contain 1 or 2 tool calls, got {calls!r}")

    valid_tools = set(allowed_canonical_tools(allow_handoff=allow_handoff))
    clean_calls: list[dict[str, Any]] = []
    phys_cnt = 0

    for c in calls:
        if not isinstance(c, dict):
            raise ValueError(f"Each tool call must be a dict, got {c!r}")
        tool = str(c.get("tool") or "").strip()
        if tool not in valid_tools:
            raise ValueError(f"Invalid or disallowed tool {tool!r}; allowed={sorted(valid_tools)}")
        if tool in PHYSICAL_CANONICAL_TOOLS:
            phys_cnt += 1
            if phys_cnt > 1:
                raise ValueError("At most 1 physical tool call is allowed per round")

        if tool == "ground":
            qs = c.get("queries")
            if not isinstance(qs, list) or not (1 <= len(qs) <= 4):
                raise ValueError(f"ground requires 1..4 queries, got {qs!r}")
            cleaned_q = [str(q).strip()[:64] for q in qs if str(q).strip()]
            if not cleaned_q:
                raise ValueError("ground queries cannot be empty")
            rec: dict[str, Any] = {"tool": "ground", "queries": cleaned_q}
            if c.get("plane_z_mm") is not None:
                rec["plane_z_mm"] = round(float(c["plane_z_mm"]), 1)
            clean_calls.append(rec)

        elif tool == "inspect_wrist":
            arm = embodiment.resolve_arm(c.get("arm"))
            tgt = _vec3(c.get("target_xyz_mm") or c.get("xyz_mm"), "target_xyz_mm")
            tgt = embodiment.workspace.clamp_xyz_mm(tgt)
            qs = c.get("queries")
            if not isinstance(qs, list) or not (1 <= len(qs) <= 4):
                raise ValueError(f"inspect_wrist requires 1..4 queries, got {qs!r}")
            wspec = embodiment.wrist_camera_for_arm(arm)
            hdist = float(c["hover_dist_mm"]) if c.get("hover_dist_mm") is not None else wspec.default_hover_dist_mm
            hdist = round(float(np.clip(hdist, 60.0, 200.0)), 1)
            clean_calls.append(
                {
                    "tool": "inspect_wrist",
                    "arm": arm,
                    "target_xyz_mm": tgt,
                    "hover_dist_mm": hdist,
                    "queries": [str(q).strip()[:64] for q in qs if str(q).strip()],
                }
            )

        elif tool == "compute":
            code = str(c.get("code") or "").strip()
            if not code:
                raise ValueError("compute requires non-empty `code`")
            clean_calls.append({"tool": "compute", "code": code[:2048]})

        elif tool == "move_pose":
            arm = embodiment.resolve_arm(c.get("arm"))
            mode = str(c.get("mode") or "free").strip().lower()
            if mode not in VALID_MOVE_MODES:
                raise ValueError(f"move_pose mode must be one of {VALID_MOVE_MODES}, got {mode!r}")
            xyz = embodiment.workspace.clamp_xyz_mm(_vec3(c["xyz_mm"], "xyz_mm")) if c.get("xyz_mm") is not None else None
            delta = _vec3(c["delta_mm"], "delta_mm") if c.get("delta_mm") is not None else None
            if xyz is None and delta is None:
                raise ValueError("move_pose requires either `xyz_mm` or `delta_mm`")
            if delta is not None:
                delta = [round(float(np.clip(v, -250.0, 250.0)), 1) for v in delta]
            rec = {"tool": "move_pose", "arm": arm, "mode": mode}
            if xyz is not None:
                rec["xyz_mm"] = xyz
            if delta is not None:
                rec["delta_mm"] = delta
            if c.get("rpy_deg") is not None:
                rec["rpy_deg"] = _vec3(c["rpy_deg"], "rpy_deg")
            if mode == "contact" and c.get("press_depth_mm") is not None:
                rec["press_depth_mm"] = round(float(np.clip(float(c["press_depth_mm"]), 0.0, 60.0)), 1)
            clean_calls.append(rec)

        elif tool == "grasp_3d":
            arm = embodiment.resolve_arm(c.get("arm"))
            xyz = embodiment.workspace.clamp_xyz_mm(_vec3(c.get("xyz_mm"), "xyz_mm"))
            app = str(c.get("approach") or "top").strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            lift = round(float(np.clip(float(c.get("lift_mm") if c.get("lift_mm") is not None else 70.0), 10.0, 200.0)), 1)
            rec = {"tool": "grasp_3d", "arm": arm, "xyz_mm": xyz, "approach": app, "lift_mm": lift}
            if c.get("yaw_deg") is not None:
                rec["yaw_deg"] = round(float(c["yaw_deg"]), 1)
            clean_calls.append(rec)

        elif tool == "place_3d":
            arm = embodiment.resolve_arm(c.get("arm"))
            dest = embodiment.workspace.clamp_xyz_mm(_vec3(c.get("dest_xyz_mm") or c.get("xyz_mm"), "dest_xyz_mm"))
            app = str(c.get("approach") or "top").strip().lower()
            if app not in VALID_APPROACHES:
                app = "top"
            clr = round(
                float(np.clip(float(c.get("clearance_mm") if c.get("clearance_mm") is not None else 110.0), 20.0, 250.0)),
                1,
            )
            rel = True if c.get("release") is None else bool(c["release"])
            rec = {"tool": "place_3d", "arm": arm, "dest_xyz_mm": dest, "approach": app, "clearance_mm": clr, "release": rel}
            if c.get("yaw_deg") is not None:
                rec["yaw_deg"] = round(float(c["yaw_deg"]), 1)
            clean_calls.append(rec)

        elif tool == "set_gripper":
            arm = embodiment.resolve_arm(c.get("arm"))
            st = str(c.get("state") or "").strip().lower()
            if st not in VALID_GRIPPER_STATES:
                raise ValueError(f"set_gripper requires state open|close, got {st!r}")
            clean_calls.append({"tool": "set_gripper", "arm": arm, "state": st})

        elif tool == "handoff":
            mode = str(c.get("mode") or "in_place_burst").strip().lower()
            if mode not in VALID_HANDOFF_MODES:
                raise ValueError(f"handoff mode must be one of {VALID_HANDOFF_MODES}, got {mode!r}")
            bs = int(c["burst_steps"]) if c.get("burst_steps") is not None else int(embodiment.default_burst_steps)
            bs = int(np.clip(bs, 25, 400))
            clean_calls.append({"tool": "handoff", "mode": mode, "burst_steps": bs})

    return {
        "reasoning": str(obj.get("reasoning") or "").strip()[:240],
        "memory_note": str(obj.get("memory_note") or "").strip()[:240],
        "calls": clean_calls,
    }


def canonicalize_legacy_tool_call(call: dict[str, Any], embodiment: EmbodimentConfig) -> list[dict[str, Any]]:
    """Deterministically map legacy simulator/vault tool calls into the 8 canonical universal tools.

    Returns a list of 0, 1, or 2 canonical tool dicts (no benchmark or task_name branching!).
    """
    t = str(call.get("tool") or "").strip()
    if t in CANONICAL_TOOLS:
        return [dict(call)]

    if t in ("observe", "verify"):
        return []

    if t == "inspect_closeup":
        return [
            {
                "tool": "inspect_wrist",
                "arm": embodiment.resolve_arm(call.get("arm")),
                "target_xyz_mm": call.get("target_xyz_mm") or call.get("xyz_mm"),
                "hover_dist_mm": call.get("hover_dist_mm"),
                "queries": list(call.get("queries") or ["object"]),
            }
        ]

    if t in ("move", "move_to"):
        rec: dict[str, Any] = {
            "tool": "move_pose",
            "arm": embodiment.resolve_arm(call.get("arm")),
            "mode": "free",
        }
        if call.get("xyz_mm") is not None:
            rec["xyz_mm"] = call["xyz_mm"]
        if call.get("delta_mm") is not None:
            rec["delta_mm"] = call["delta_mm"]
        if call.get("rpy_deg") is not None or call.get("rot_deg") is not None:
            rec["rpy_deg"] = call.get("rpy_deg") or call.get("rot_deg")
        return [rec]

    if t in ("press_3d", "nudge_3d"):
        rec = {
            "tool": "move_pose",
            "arm": embodiment.resolve_arm(call.get("arm")),
            "mode": "contact",
        }
        if call.get("xyz_mm") is not None:
            rec["xyz_mm"] = call["xyz_mm"]
        elif call.get("start_xyz_mm") is not None:
            rec["xyz_mm"] = call["start_xyz_mm"]
        if call.get("delta_mm") is not None:
            rec["delta_mm"] = call["delta_mm"]
        if call.get("press_depth_mm") is not None:
            rec["press_depth_mm"] = call["press_depth_mm"]
        return [rec]

    if t == "gripper":
        return [
            {
                "tool": "set_gripper",
                "arm": embodiment.resolve_arm(call.get("arm")),
                "state": str(call.get("state") or "open").strip().lower(),
            }
        ]

    if t == "recover_home":
        return [
            {
                "tool": "handoff",
                "mode": "canonical_home",
                "burst_steps": int(embodiment.default_burst_steps),
            }
        ]

    if t == "return_act":
        legacy_hm = str(call.get("handoff_mode") or "table_repaired").strip().lower()
        mode_map = {
            "direct_keep": "direct_keep",
            "pregrasp_stage": "in_place_burst",
            "table_repaired": "canonical_home",
            "in_place_burst": "in_place_burst",
            "canonical_home": "canonical_home",
        }
        return [
            {
                "tool": "handoff",
                "mode": mode_map.get(legacy_hm, "canonical_home"),
                "burst_steps": int(call.get("burst_steps") or embodiment.default_burst_steps),
            }
        ]

    if t == "clear_and_center":
        arm = embodiment.resolve_arm(call.get("arm"))
        tgt = call.get("target_xyz_mm") or call.get("xyz_mm")
        out_calls: list[dict[str, Any]] = []
        if tgt is not None:
            out_calls.append({"tool": "move_pose", "arm": arm, "mode": "contact", "xyz_mm": tgt})
        if call.get("handoff_after", True):
            out_calls.append(
                {"tool": "handoff", "mode": "canonical_home", "burst_steps": int(embodiment.default_burst_steps)}
            )
        return out_calls

    raise ValueError(f"Unrecognized legacy tool name: {t!r}")
