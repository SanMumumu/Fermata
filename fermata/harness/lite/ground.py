"""lite harness Grounding: 1.8x expanded 224x224 local zoom preview crops with center/top crosshairs
plus explicit top_z_mm, mid_height_z_mm, and top_center_xyz_mm fields (strictly public RGB + geometry).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from fermata.harness.ground import CAMERAS, OpenVocabGrounderCore as OpenVocabGrounderLite, decode_grounding_core, extract_parent_noun, sanitize_phrase_core as sanitize_phrase_lite


def render_zoom_crop_lite(
    rgb_224: np.ndarray,
    bbox_2d: list[float],
    *,
    expand: float = 1.8,
    out_size: int = 224,
) -> np.ndarray:
    """Crop an expanded 1.8x square region around bbox_2d, resize to 224x224, and mark center (cyan) & top-center (yellow)."""
    arr = np.asarray(rgb_224, dtype=np.uint8)
    h, w = arr.shape[:2]
    u0, v0, u1, v1 = [float(x) for x in bbox_2d]
    cx = 0.5 * (u0 + u1)
    cy = 0.5 * (v0 + v1)
    bw = max(6.0, u1 - u0)
    bh = max(6.0, v1 - v0)
    half = max(24.0, 0.5 * float(expand) * max(bw, bh))
    half = min(half, 0.5 * float(min(h, w)))

    x0 = max(0.0, min(float(w) - 2.0 * half, cx - half))
    y0 = max(0.0, min(float(h) - 2.0 * half, cy - half))
    x1 = min(float(w), x0 + 2.0 * half)
    y1 = min(float(h), y0 + 2.0 * half)

    ix0, iy0, ix1, iy1 = int(round(x0)), int(round(y0)), max(int(round(x0)) + 2, int(round(x1))), max(int(round(y0)) + 2, int(round(y1)))
    crop_pil = Image.fromarray(arr[iy0:iy1, ix0:ix1]).resize((out_size, out_size), Image.BICUBIC)
    draw = ImageDraw.Draw(crop_pil)

    def _to_crop(px: float, py: float) -> tuple[int, int]:
        sx = (px - ix0) / max(1.0, float(ix1 - ix0)) * (out_size - 1)
        sy = (py - iy0) / max(1.0, float(iy1 - iy0)) * (out_size - 1)
        return int(np.clip(round(sx), 0, out_size - 1)), int(np.clip(round(sy), 0, out_size - 1))

    def _cross(pt: tuple[int, int], color: tuple[int, int, int], rad: int = 7) -> None:
        x, y = pt
        draw.line((x - rad, y, x + rad, y), fill=color, width=2)
        draw.line((x, y - rad, x, y + rad), fill=color, width=2)
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline=color, width=1)

    # Cyan crosshair at 2D bbox center; yellow crosshair at 2D top-center (press/button/handle contact cue)
    _cross(_to_crop(cx, cy), (0, 255, 255), rad=7)
    _cross(_to_crop(cx, v0 + 0.08 * bh), (255, 230, 0), rad=7)
    return np.asarray(crop_pil, dtype=np.uint8)


def decode_grounding_lite(
    raw: dict[str, Any],
    snapshot: dict[str, Any],
    queries: list[str],
    *,
    max_zoom_crops: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Decode multi-instance 3D Visual Hull / tabletop grounding + enrich height fields + build up to 2 zoom crops."""
    decoded = decode_grounding_core(raw, snapshot, queries)
    images = snapshot.get("images") or {}
    zoom_crops: list[dict[str, Any]] = []

    for q, info in decoded.items():
        insts = info.get("instances") or []
        for inst in insts:
            w_xyz = inst.get("world_xyz_mm")
            min_xyz = inst.get("min_xyz_mm")
            top_z = inst.get("top_z_mm")
            if w_xyz is not None and min_xyz is not None and top_z is not None:
                mid_z = round(0.5 * (float(min_xyz[2]) + float(top_z)), 1)
                inst["mid_height_z_mm"] = mid_z
                inst["top_center_xyz_mm"] = [round(float(w_xyz[0]), 1), round(float(w_xyz[1]), 1), round(float(top_z), 1)]
            elif w_xyz is not None and top_z is not None:
                inst["mid_height_z_mm"] = round(float(w_xyz[2]), 1)
                inst["top_center_xyz_mm"] = [round(float(w_xyz[0]), 1), round(float(w_xyz[1]), 1), round(float(top_z), 1)]

        if len(zoom_crops) < int(max_zoom_crops) and insts:
            best_inst = insts[0]
            pview = str(best_inst.get("primary_view") or "head_camera")
            bbox = best_inst.get("bbox_2d")
            if pview in images and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                crop_rgb = render_zoom_crop_lite(images[pview], list(bbox), expand=1.8)
                zoom_crops.append(
                    {
                        "query": q,
                        "primary_view": pview,
                        "bbox_2d": [round(float(v), 1) for v in bbox],
                        "crop_rgb": crop_rgb,
                    }
                )

    return decoded, zoom_crops


__all__ = [
    "CAMERAS",
    "OpenVocabGrounderLite",
    "decode_grounding_lite",
    "extract_parent_noun",
    "render_zoom_crop_lite",
    "sanitize_phrase_lite",
]
