"""Turn-0 Pre-Decision Structured 3D Scene Generator ([PRE-GROUNDED 3D SCENE]) for RoboDojo harness.

Strictly zero task name hardcoding:
- Extracts generic object noun phrases purely linguistically from raw `task_language`.
- Runs `DojoGrounder` (SAM3 + Confidence-Gated Calibrated Metric Depth + Color/Size attributes + 1.8x
  high-resolution crops for small targets) before Turn-0 VLM generation.
- Injects compact structured 3D coordinates, `est_table_z_mm`, and calibrated ARX-X5 gripper occupancy.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from fermata.harness.robodojo.embodiment import (
    ARX_X5_ROBODOJO,
    EmbodimentConfigDojo,
    OCCUPIED_APERTURE_MAX_ARX,
    OCCUPIED_APERTURE_MIN_ARX,
)
from fermata.harness.robodojo.ground import DojoGrounder, sanitize_phrase_dojo

# Purely linguistic English function words & common verbs (0 benchmark task names)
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
        "adjust", "align", "scan", "make", "get", "bring", "keep", "sort", "arrange",
        "store", "classify", "solve", "match", "imitate", "build", "fill", "pack",
        "leave", "release", "let", "go", "switch", "slide", "drag", "sweep", "wipe",
        "size", "order", "color", "shape", "height", "level", "direction", "way",
        "largest", "smallest", "correct", "corresponding", "according", "shown", "given",
        "complete", "completing", "select", "selecting", "choose", "choosing", "placing",
        "picking", "grasping", "moving", "putting", "stacking", "sorting", "arranging",
        "storing", "classifying", "solving", "matching", "pouring", "folding", "sweeping",
        "hanging", "packing", "building", "filling", "inserting", "plugging", "pressing",
        "reset", "resetting", "return", "returning", "initial", "original", "home", "default",
        "starting", "missing", "needed", "required", "desired", "target", "finish", "finished",
        "done", "task", "step", "steps", "sequence", "based", "following", "appropriate",
        "proper", "right", "exact", "value", "result", "answer", "form", "make", "create",
    }
)

# 100% generic tabletop visual fallback nouns (zero benchmark task names)
_GENERIC_TABLETOP_FALLBACK_QUERIES: tuple[str, ...] = ("object", "block", "container", "pad")

_MODIFIER_ONLY_WORDS = frozenset(
    {
        "black", "white", "red", "blue", "green", "yellow", "gray", "grey", "orange",
        "pink", "purple", "brown", "silver", "gold", "wooden", "plastic", "metal",
        "small", "large", "big", "medium", "tall", "short", "digital", "round",
        "square", "empty", "full", "clean", "dirty", "smooth", "textured", "matte",
        "glossy", "shiny", "dark", "light", "bright", "opaque", "transparent", "clear",
        "thick", "thin", "wide", "narrow", "long", "heavy", "soft", "hard",
        "rectangular", "circular", "shaped", "colored", "marked", "different", "various",
    }
)

_CLAUSE_SPLIT_RE = re.compile(
    r"\b(?:and|then|into|onto|in|on|to|from|with|by|over|under|near|beside|between|inside|at|using|use|off)\b|[,;.]",
    flags=re.IGNORECASE,
)


def _maybe_add(phrase: str, out: list[str], seen: set[str]) -> None:
    p = re.sub(r"\s+", " ", phrase.strip())
    if not p or len(p) < 2 or p.isdigit():
        return
    toks = [t for t in p.split() if t]
    if not toks or all((t in _MODIFIER_ONLY_WORDS or len(t) <= 1) for t in toks):
        return
    if p not in seen:
        seen.add(p)
        out.append(p)


def extract_instruction_phrases_dojo(instruction: str, *, max_phrases: int = 4) -> list[str]:
    """Purely linguistic noun-phrase extraction from raw natural-language instruction."""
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
        while toks and toks[0] in _STOPWORDS:
            toks.pop(0)
        while toks and toks[-1] in _STOPWORDS:
            toks.pop()
        sub: list[str] = []
        for tok in toks:
            if tok in _STOPWORDS:
                if sub:
                    _maybe_add(" ".join(sub[:4]), candidates, seen)
                    sub = []
            else:
                sub.append(tok)
        if sub:
            _maybe_add(" ".join(sub[:4]), candidates, seen)

    expanded: list[str] = []
    exp_seen: set[str] = set()
    for cand in candidates:
        toks = cand.split()
        core = list(toks)
        while len(core) > 1 and core[0] in _MODIFIER_ONLY_WORDS:
            core.pop(0)
        while len(core) > 1 and core[-1] in _MODIFIER_ONLY_WORDS:
            core.pop()
        core_str = " ".join(core[:3])
        if core_str and core_str != cand:
            _maybe_add(core_str, expanded, exp_seen)
        _maybe_add(" ".join(toks[:3]), expanded, exp_seen)
        if len(core) >= 2:
            head_noun = core[-1]
            if len(head_noun) >= 3 and head_noun not in _MODIFIER_ONLY_WORDS:
                _maybe_add(head_noun, expanded, exp_seen)

    final: list[str] = []
    norm_seen: set[str] = set()
    for p in expanded:
        stem = p[:-1] if len(p) > 4 and p.endswith("s") and not p.endswith("ss") else p
        if stem in norm_seen:
            continue
        norm_seen.add(stem)
        try:
            final.append(sanitize_phrase_dojo(p))
        except ValueError:
            continue
        if len(final) >= int(max_phrases):
            break
    return final


def build_turn0_pregrounded_scene_dojo(
    instruction: str,
    cam_images: dict[str, np.ndarray],
    qpos14: np.ndarray,
    robot_state: dict[str, Any],
    grounder: DojoGrounder | None,
    *,
    ee_pose: dict[str, np.ndarray] | None = None,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    max_phrases: int = 4,
    max_zoom_crops: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Run Turn-0 pre-grounding + calibrated metric depth + 1.8x crops before Turn-0 VLM call."""
    phrases = extract_instruction_phrases_dojo(instruction, max_phrases=max_phrases)
    l_ap = float(robot_state.get("left_gripper", 1.0))
    r_ap = float(robot_state.get("right_gripper", 1.0))
    arm_state = {
        "left": {
            "tcp_xyz_mm": robot_state.get("left_tcp_xyz_mm"),
            "aperture": round(l_ap, 3),
            "is_holding_object": bool(OCCUPIED_APERTURE_MIN_ARX < l_ap < OCCUPIED_APERTURE_MAX_ARX),
        },
        "right": {
            "tcp_xyz_mm": robot_state.get("right_tcp_xyz_mm"),
            "aperture": round(r_ap, 3),
            "is_holding_object": bool(OCCUPIED_APERTURE_MIN_ARX < r_ap < OCCUPIED_APERTURE_MAX_ARX),
        },
    }

    if grounder is None or not phrases:
        default_calib = {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(cfg.nominal_table_z_m),
            "arm_mask_head": None,
            "reason": "no_grounder_or_phrases",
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

    targets, zoom_crops, depth_calib = grounder.perceive_and_localize(
        cam_images,
        phrases,
        qpos14=qpos14,
        ee_pose=ee_pose,
        max_zoom_crops=max_zoom_crops,
        need_depth=True,
    )
    est_table_z_mm = round(float(depth_calib.get("est_table_z_m", cfg.nominal_table_z_m)) * 1000.0, 1)

    def _collect_objs(q_list: list[str], t_map: dict[str, Any], start_idx: int) -> list[dict[str, Any]]:
        out_objs: list[dict[str, Any]] = []
        idx = int(start_idx)
        for q in q_list:
            info = t_map.get(q) or {}
            for inst in (info.get("instances") or [])[:4]:
                w_xyz = inst.get("world_xyz_mm")
                if w_xyz is None:
                    continue
                sc = float(inst.get("score") or 0.0)
                if sc < 0.25:
                    continue
                if not (est_table_z_mm - 20.0 <= float(w_xyz[2]) <= est_table_z_mm + 260.0):
                    continue
                entry: dict[str, Any] = {
                    "obj_id": f"obj_{idx}",
                    "label": q,
                    "xyz_mm": w_xyz,
                    "top_z_mm": inst.get("top_z_mm"),
                    "mid_height_z_mm": inst.get("mid_height_z_mm"),
                    "bbox_extents_mm": inst.get("extent_mm"),
                    "view_source": inst.get("view_source"),
                    "score": inst.get("score"),
                }
                if inst.get("top_center_xyz_mm") is not None:
                    entry["top_center_xyz_mm"] = inst.get("top_center_xyz_mm")
                if inst.get("color") and inst["color"] != "unknown":
                    entry["color"] = inst["color"]
                if inst.get("yaw_deg"):
                    entry["yaw_deg"] = inst["yaw_deg"]
                out_objs.append(entry)
                idx += 1
                if idx >= 12:
                    return out_objs
        return out_objs

    objects = _collect_objs(phrases, targets, 0)
    used_queries = list(phrases)
    if len(objects) < 2:
        fb_queries = [q for q in _GENERIC_TABLETOP_FALLBACK_QUERIES if q not in used_queries]
        if fb_queries:
            fb_targets, fb_crops, _ = grounder.perceive_and_localize(
                cam_images,
                fb_queries,
                qpos14=qpos14,
                ee_pose=ee_pose,
                max_zoom_crops=max(0, max_zoom_crops - len(zoom_crops)),
                need_depth=False,
            )
            objects.extend(_collect_objs(fb_queries, fb_targets, len(objects)))
            if fb_crops and len(zoom_crops) < max_zoom_crops:
                zoom_crops.extend(fb_crops[: max_zoom_crops - len(zoom_crops)])
            used_queries.extend(fb_queries)

    scene = {
        "queries": used_queries,
        "est_table_z_mm": est_table_z_mm,
        "depth_calibrated": bool(depth_calib.get("ok")),
        "arms": arm_state,
        "objects": objects,
    }
    return scene, zoom_crops, depth_calib


def format_pregrounded_scene_text_dojo(scene: dict[str, Any] | None) -> str:
    """Render compact, token-efficient [PRE-GROUNDED 3D SCENE] block for Turn-0 prompt injection."""
    if not scene:
        return ""
    lines = ["[PRE-GROUNDED 3D SCENE]"]
    cal_tag = "calibrated" if scene.get("depth_calibrated") else "nominal"
    lines.append(f"est_table_z_mm={scene.get('est_table_z_mm', 765.0)} ({cal_tag})")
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
            yaw = f" yaw_deg={o['yaw_deg']}" if o.get("yaw_deg") else ""
            lines.append(
                f"- {o['obj_id']} ({o['label']}{col}): xyz_mm={o['xyz_mm']} "
                f"top_z_mm={o.get('top_z_mm')} bbox_extents_mm={o.get('bbox_extents_mm')}{yaw} "
                f"view_source={o.get('view_source')}"
            )
    return "\n".join(lines)


__all__ = [
    "build_turn0_pregrounded_scene_dojo",
    "extract_instruction_phrases_dojo",
    "format_pregrounded_scene_text_dojo",
]
