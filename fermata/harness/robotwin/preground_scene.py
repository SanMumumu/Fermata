"""Mechanism 2: Pre-Decision Turn-0 Structured 3D Scene Table ([PRE-GROUNDED 3D SCENE]).

Extracts generic object noun phrases from the natural-language task instruction using purely
linguistic stopword/verb filtering (zero hardcoded task names), runs SAM3 + Mechanism 1 calibrated
metric depth before Turn-0 VLM generation, and formats a compact structured 3D scene table.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from fermata.harness.robotwin.embodiment import ALOHA_ROBOTWIN, EmbodimentConfig, URDFSphereFK, get_urdf_fk
from fermata.harness.robotwin.ground import (
    SharedPerceptionClient,
    decode_grounding,
    sanitize_phrase,
)

from fermata.harness.robotwin.tool_bank import (
    OCCUPIED_APERTURE_MAX as ARM_HOLDING_APERTURE_MAX,
    OCCUPIED_APERTURE_MIN as ARM_HOLDING_APERTURE_MIN,
)

# Purely linguistic English function words & common manipulation verbs (zero benchmark task names)
_STOPWORDS = frozenset(
    {
        "a", "an", "the", "this", "that", "these", "those", "my", "your", "its", "their",
        "in", "on", "at", "to", "into", "onto", "from", "of", "for", "with", "by", "as",
        "up", "down", "out", "off", "over", "under", "above", "below", "near", "next",
        "beside", "between", "inside", "outside", "through", "across", "along", "around",
        "toward", "towards", "back", "away", "together", "apart", "and", "or", "then",
        "so", "while", "until", "after", "before", "both", "all", "each", "two", "three",
        "one", "first", "second", "third", "same", "other", "another", "it", "them",
        "left", "right", "top", "bottom", "front", "side", "center", "middle", "table",
        "tabletop", "surface", "workspace", "position", "spot", "location", "place",
        "arm", "arms", "hand", "hands", "gripper", "grippers", "robot", "robotic", "upright",
        "straight", "flat", "gently", "carefully", "firmly", "completely", "properly",
        "use", "using", "pick", "grasp", "grab", "lift", "take", "hold", "move", "put",
        "set", "drop", "push", "pull", "press", "click", "hit", "tap", "beat", "strike",
        "open", "close", "shut", "turn", "rotate", "flip", "stack", "hang",
        "dump", "pour", "empty", "shake", "handover", "pass", "transfer", "insert",
        "adjust", "align", "scan", "make", "get", "bring", "keep",
        "leave", "release", "let", "go", "switch", "slide", "drag", "sweep", "wipe",
        "size", "order", "color", "shape", "height", "level", "direction", "way",
    }
)

_MODIFIER_ONLY_WORDS = frozenset(
    {
        "black", "white", "red", "blue", "green", "yellow", "gray", "grey", "orange",
        "pink", "purple", "brown", "silver", "gold", "wooden", "plastic", "metal",
        "small", "large", "big", "medium", "tall", "short", "digital", "round",
        "square", "empty", "full", "clean", "dirty",
        "smooth", "textured", "matte", "glossy", "shiny", "dark", "light", "bright",
        "reddish", "brownish", "bluish", "greenish", "yellowish", "opaque", "transparent",
        "clear", "thick", "thin", "wide", "narrow", "long", "heavy", "soft", "hard",
        "centered", "tapping", "sized", "palm", "screen", "rectangular", "circular",
        "shaped", "colored", "marked", "end", "sides", "body", "mark", "navy", "turquoise",
    }
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:and|then|into|onto|in|on|to|from|with|by|over|under|near|beside|between|inside|at|using|use|onto|off)\b|[,;.]",
    flags=re.IGNORECASE,
)


def extract_instruction_phrases(instruction: str, *, max_phrases: int = 4) -> list[str]:
    """Purely linguistic extraction of concise object noun phrases from a natural-language instruction."""
    raw_txt = re.sub(r"['’]s\b", "", str(instruction or ""))
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", raw_txt).lower()
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    raw_chunks = _CLAUSE_SPLIT_RE.split(text)
    candidates: list[str] = []
    seen: set[str] = set()

    for chunk in raw_chunks:
        toks = [t for t in chunk.strip().split() if t]
        # Trim leading/trailing stopwords & generic verbs
        while toks and toks[0] in _STOPWORDS:
            toks.pop(0)
        while toks and toks[-1] in _STOPWORDS:
            toks.pop()
        # Split on any remaining interior stopword
        sub: list[str] = []
        for tok in toks:
            if tok in _STOPWORDS:
                if sub:
                    phrase = " ".join(sub[:4])
                    sub = []
                    _maybe_add(phrase, candidates, seen)
            else:
                sub.append(tok)
        if sub:
            phrase = " ".join(sub[:4])
            _maybe_add(phrase, candidates, seen)

    # Expand with stripped head-noun fallbacks for multi-word descriptive phrases
    expanded: list[str] = []
    exp_seen: set[str] = set()
    for cand in candidates:
        toks = cand.split()
        core = list(toks)
        while len(core) > 1 and core[0] in _MODIFIER_ONLY_WORDS:
            core.pop(0)
        while len(core) > 1 and core[-1] in _MODIFIER_ONLY_WORDS:
            core.pop()
        # Prefer concise stripped core first if original was 3+ words with modifiers, then original
        core_str = " ".join(core[:3])
        if core_str and core_str != cand:
            _maybe_add(core_str, expanded, exp_seen)
        _maybe_add(" ".join(toks[:3]), expanded, exp_seen)
        if len(core) >= 2:
            head_noun = core[-1]
            if len(head_noun) >= 3 and head_noun not in _MODIFIER_ONLY_WORDS:
                _maybe_add(head_noun, expanded, exp_seen)

    # Deduplicate singular/plural near-duplicates while keeping order
    final: list[str] = []
    norm_seen: set[str] = set()
    for p in expanded:
        stem = p[:-1] if len(p) > 4 and p.endswith("s") and not p.endswith("ss") else p
        if stem in norm_seen:
            continue
        norm_seen.add(stem)
        try:
            final.append(sanitize_phrase(p))
        except ValueError:
            continue
        if len(final) >= int(max_phrases):
            break
    return final


def _maybe_add(phrase: str, out: list[str], seen: set[str]) -> None:
    p = re.sub(r"\s+", " ", phrase.strip())
    if not p or len(p) < 2 or p.isdigit():
        return
    toks = [t for t in p.split() if t]
    if not toks or all(
        (t in _MODIFIER_ONLY_WORDS or all(sub in _MODIFIER_ONLY_WORDS for sub in t.split("-") if sub) or len(t) <= 1)
        for t in toks
    ):
        return
    if p not in seen:
        seen.add(p)
        out.append(p)


def build_turn0_pregrounded_scene(
    instruction: str,
    snapshot: dict[str, Any],
    perception: SharedPerceptionClient | Any | None,
    *,
    fk: URDFSphereFK | None = None,
    cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
    max_phrases: int = 4,
    max_zoom_crops: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Turn-0 pre-grounding + Mechanism 1 depth calibration before the first VLM call.

    Returns:
      - scene_dict: compact structured dict for [PRE-GROUNDED 3D SCENE] injection
      - zoom_crops: up to 2 expanded 1.8x crops of detected scene objects
      - depth_calib: full Mechanism 1 calibration result (incl. est_table_z_m, depth_m, arm_mask_head)
    """
    phrases = extract_instruction_phrases(instruction, max_phrases=max_phrases)
    robot = snapshot["robot"]
    l_ap = float(robot.get("left_gripper_aperture", 1.0))
    r_ap = float(robot.get("right_gripper_aperture", 1.0))
    arm_state = {
        "left": {
            "ee_xyz_mm": robot["left_ee_xyz_mm"],
            "tcp_xyz_mm": robot.get("left_tcp_xyz_mm"),
            "aperture": round(l_ap, 3),
            "is_holding_object": bool(ARM_HOLDING_APERTURE_MIN < l_ap < ARM_HOLDING_APERTURE_MAX),
        },
        "right": {
            "ee_xyz_mm": robot["right_ee_xyz_mm"],
            "tcp_xyz_mm": robot.get("right_tcp_xyz_mm"),
            "aperture": round(r_ap, 3),
            "is_holding_object": bool(ARM_HOLDING_APERTURE_MIN < r_ap < ARM_HOLDING_APERTURE_MAX),
        },
    }

    if perception is None:
        default_calib = {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(cfg.nominal_table_z_m),
            "arm_mask_head": None,
            "reason": "no_perception_client",
        }
        return (
            {
                "queries": phrases,
                "est_table_z_mm": round(float(cfg.nominal_table_z_m) * 1000.0, 1),
                "depth_calibrated": False,
                "arms": arm_state,
                "objects": [],
            },
            [],
            default_calib,
        )

    raw = perception.perceive(phrases, snapshot["images"], need_depth=True)
    decoded, zoom_crops, depth_calib = decode_grounding(
        raw,
        snapshot,
        phrases,
        fk=fk or get_urdf_fk(cfg),
        cfg=cfg,
        max_zoom_crops=max_zoom_crops,
    )

    est_table_z_mm = round(float(depth_calib.get("est_table_z_m", cfg.nominal_table_z_m)) * 1000.0, 1)
    objects: list[dict[str, Any]] = []
    obj_counter = 0
    for q in phrases:
        info = decoded.get(q) or {}
        for inst in (info.get("instances") or [])[:3]:
            w_xyz = inst.get("world_xyz_mm")
            if w_xyz is None:
                continue
            sc = float(inst.get("score") or 0.0)
            if sc < 0.32:
                continue
            if not (est_table_z_mm - 18.0 <= float(w_xyz[2]) <= est_table_z_mm + 190.0):
                continue
            tz_val = inst.get("top_z_mm")
            if tz_val is not None and float(tz_val) > est_table_z_mm + 220.0:
                continue
            entry: dict[str, Any] = {
                "obj_id": f"obj_{obj_counter}",
                "label": q,
                "xyz_mm": w_xyz,
                "top_z_mm": tz_val,
                "mid_height_z_mm": inst.get("mid_height_z_mm"),
                "bbox_extents_mm": inst.get("extent_mm"),
                "view_source": inst.get("view_source") or inst.get("status"),
                "score": inst.get("score"),
            }
            if inst.get("top_center_xyz_mm") is not None:
                entry["top_center_xyz_mm"] = inst.get("top_center_xyz_mm")
            if inst.get("color") and inst["color"] != "unknown":
                entry["color"] = inst["color"]
            if inst.get("pose_hint"):
                entry["pose_hint"] = inst["pose_hint"]
            objects.append(entry)
            obj_counter += 1
            if obj_counter >= 10:
                break
        if obj_counter >= 10:
            break

    scene = {
        "queries": phrases,
        "est_table_z_mm": est_table_z_mm,
        "depth_calibrated": bool(depth_calib.get("ok")),
        "arms": arm_state,
        "objects": objects,
    }
    return scene, zoom_crops, depth_calib


def format_pregrounded_scene_text(scene: dict[str, Any] | None) -> str:
    """Render compact, token-efficient [PRE-GROUNDED 3D SCENE] block for Turn-0 prompt injection."""
    if not scene:
        return ""
    lines = ["[PRE-GROUNDED 3D SCENE]"]
    cal_tag = "calibrated" if scene.get("depth_calibrated") else "nominal"
    lines.append(f"est_table_z_mm={scene.get('est_table_z_mm', 740.0)} ({cal_tag})")
    arms = scene.get("arms") or {}
    la = arms.get("left") or {}
    ra = arms.get("right") or {}
    lines.append(
        f"grippers: left(aperture={la.get('aperture')}, is_holding_object={str(bool(la.get('is_holding_object'))).lower()}) "
        f"right(aperture={ra.get('aperture')}, is_holding_object={str(bool(ra.get('is_holding_object'))).lower()})"
    )
    objs = scene.get("objects") or []
    if not objs:
        lines.append("objects: none_detected (call ground(queries) if needed)")
    else:
        for o in objs:
            col = f" color={o['color']}" if o.get("color") else ""
            tc_str = f" top_center_xyz_mm={o['top_center_xyz_mm']}" if o.get("top_center_xyz_mm") is not None else ""
            lines.append(
                f"- {o['obj_id']} ({o['label']}{col}): xyz_mm={o['xyz_mm']} "
                f"top_z_mm={o.get('top_z_mm')}{tc_str} bbox_extents_mm={o.get('bbox_extents_mm')} "
                f"view_source={o.get('view_source')}"
            )
    return "\n".join(lines)


__all__ = [
    "build_turn0_pregrounded_scene",
    "extract_instruction_phrases",
    "format_pregrounded_scene_text",
]
