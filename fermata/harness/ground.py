"""Multi-instance SAM3 open-vocabulary grounder with 3D Visual Hull ray carving & single-view fallback.

Strictly public-observation compliant: uses ONLY 3-camera RGB + calibrated camera projections
and robot proprioception (zero privileged simulator actor poses or meshes).
"""

from __future__ import annotations
from fermata.paths import CAPTAIN_ROOT, FERMATA_ROOT, SAM3_CHECKPOINT

import contextlib
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Any

import cv2
import numpy as np

CAMERAS = ("head_camera", "left_camera", "right_camera")
RETRY_ROOT = FERMATA_ROOT
SAM_PYTHON = CAPTAIN_ROOT / "harness/.venv-sam3/bin/python"
SAM3_WEIGHTS = SAM3_CHECKPOINT

MASK_SIZE = 224
MIN_SCORE_CORE = 0.30
FALLBACK_MIN_SCORE_CORE = 0.12
SAM3_INTERNAL_THRESH = 0.10
MAX_INSTANCES = 3
NMS_IOU_THRESH = 0.65
MIN_MASK_PIXELS = 8
DILATE_RADIUS_PX = 5
MIN_RAY_ANGLE_DEG = 8.0
NOMINAL_TABLE_Z_M = 0.740
WORKSPACE_BOUNDS_M = (
    (-0.65, 0.65),  # x
    (-0.55, 0.55),  # y
    (0.68, 1.35),   # z
)
# Nominal ALOHA-Agilex tabletop bounds in RoboTwin ([-0.59,0.59] x [-0.34,0.34]) used to prevent depth overshoot.
TABLETOP_CLAMP_XY_M = (
    (-0.52, 0.52),  # x
    (-0.34, 0.34),  # y
)
PART_SUFFIXES = frozenset(
    {
        "handle",
        "edge",
        "button",
        "hook",
        "lid",
        "knob",
        "rim",
        "top",
        "cap",
        "door",
        "tip",
        "spout",
        "grip",
        "lever",
        "switch",
        "slot",
        "mouth",
        "base",
        "neck",
        "head",
    }
)


def extract_parent_noun(phrase: str) -> str | None:
    """Strip trailing part suffixes (e.g. 'microwave handle' -> 'microwave', 'microwave door edge' -> 'microwave')."""
    tokens = phrase.replace("_", " ").strip().split()
    if len(tokens) < 2:
        return None
    end = len(tokens)
    while end > 1 and tokens[end - 1].lower() in PART_SUFFIXES:
        end -= 1
    if end == len(tokens):
        return None
    parent = " ".join(tokens[:end]).strip()
    return parent if parent and parent.lower() != phrase.strip().lower() else None


def sanitize_phrase_core(text: Any) -> str:
    if not isinstance(text, str):
        raise ValueError("ground query must be a string")
    cleaned = re.sub(r"\s+", " ", text.strip())
    if not 1 <= len(cleaned) <= 64 or not all(c.isalnum() or c in " _-." for c in cleaned):
        raise ValueError(f"Invalid ground query phrase: {text!r}")
    return cleaned


def pack_mask_224(mask: np.ndarray) -> bytes:
    m = (mask > 0).astype(np.uint8)
    if m.shape != (MASK_SIZE, MASK_SIZE):
        m = cv2.resize(m, (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST)
    return np.packbits(m.reshape(-1)).tobytes()


def unpack_mask_224(packed: bytes) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[: MASK_SIZE * MASK_SIZE]
    return bits.reshape((MASK_SIZE, MASK_SIZE)).astype(np.uint8)


def extract_top_instances(
    output: dict[str, Any],
    *,
    min_score: float = MIN_SCORE_CORE,
    max_instances: int = MAX_INSTANCES,
    nms_iou: float = NMS_IOU_THRESH,
    min_pixels: int = MIN_MASK_PIXELS,
) -> list[dict[str, Any]]:
    """Extract up to top-K distinct foreground masks without dropping multi-instance siblings."""
    scores = output["scores"].float().cpu().numpy()
    if len(scores) == 0:
        return []
    order = np.argsort(scores)[::-1]
    kept: list[dict[str, Any]] = []
    kept_masks: list[np.ndarray] = []

    for idx in order:
        sc = float(scores[idx])
        if sc < min_score:
            break
        raw_mask = output["masks"][idx].squeeze(0).cpu().numpy() > 0
        m224 = cv2.resize(raw_mask.astype(np.uint8), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_NEAREST) > 0
        pix = int(m224.sum())
        if pix < min_pixels:
            continue
        # Suppress near-identical duplicate detections of the same instance, NOT distinct siblings.
        duplicate = False
        for prev in kept_masks:
            inter = int(np.logical_and(m224, prev).sum())
            if inter > 0:
                union = int(np.logical_or(m224, prev).sum())
                if inter / max(1, union) > nms_iou:
                    duplicate = True
                    break
        if duplicate:
            continue

        ys, xs = np.nonzero(m224)
        cx = float(xs.mean())
        cy = float(ys.mean())
        kept_masks.append(m224)
        kept.append(
            {
                "score": round(sc, 4),
                "bbox_2d": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                "centroid_2d": [round(cx, 1), round(cy, 1)],
                "mask_pixels": pix,
                "mask_packed": pack_mask_224(m224),
            }
        )
        if len(kept) >= max_instances:
            break

    # Deterministic left-to-right ordering by horizontal centroid x.
    kept.sort(key=lambda item: (item["centroid_2d"][0], -item["score"]))
    for inst_id, item in enumerate(kept):
        item["instance_id"] = inst_id
    return kept


def _camera_center(proj: np.ndarray) -> np.ndarray:
    return np.linalg.solve(proj[:, :3], -proj[:, 3])


def _pixel_rays(proj: np.ndarray, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (camera_center_m (3,), unit_ray_dirs (N, 3)) oriented in front of the camera."""
    c = _camera_center(proj)
    pinv_m = np.linalg.pinv(proj[:, :3])
    ones = np.ones((len(uv), 1), dtype=np.float64)
    hom = np.concatenate([uv.astype(np.float64), ones], axis=1)
    dirs = hom @ pinv_m.T
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)
    # Ensure rays point in positive camera depth direction.
    test_pts = c[None, :] + dirs * 0.5
    test_h = np.concatenate([test_pts, ones], axis=1)
    z_cam = (test_h @ proj[2, :].T)
    flip = z_cam < 0
    if np.any(flip):
        dirs[flip] = -dirs[flip]
    return c, dirs


def _sample_mask_pixels(mask_224: np.ndarray, max_rays: int = 256) -> np.ndarray:
    """Uniformly subsample foreground (u, v) pixels covering the full mask extent."""
    ys, xs = np.nonzero(mask_224 > 0)
    n = len(xs)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if n <= max_rays:
        return np.stack([xs, ys], axis=1).astype(np.float64)
    idx = np.linspace(0, n - 1, max_rays, dtype=int)
    return np.stack([xs[idx], ys[idx]], axis=1).astype(np.float64)


def _dilate_mask(mask_224: np.ndarray, radius_px: int = DILATE_RADIUS_PX) -> np.ndarray:
    k = 2 * radius_px + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate((mask_224 > 0).astype(np.uint8), kernel)


def _project_points(proj: np.ndarray, pts_m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ones = np.ones((len(pts_m), 1), dtype=np.float64)
    hom = np.concatenate([pts_m, ones], axis=1)
    uvw = hom @ proj.T
    z = uvw[:, 2]
    valid_z = z > 1e-4
    u = np.where(valid_z, uvw[:, 0] / np.where(valid_z, z, 1.0), -1.0)
    v = np.where(valid_z, uvw[:, 1] / np.where(valid_z, z, 1.0), -1.0)
    return u, v, valid_z


def _filter_workspace(pts_m: np.ndarray) -> np.ndarray:
    (x0, x1), (y0, y1), (z0, z1) = WORKSPACE_BOUNDS_M
    keep = (
        (pts_m[:, 0] >= x0)
        & (pts_m[:, 0] <= x1)
        & (pts_m[:, 1] >= y0)
        & (pts_m[:, 1] <= y1)
        & (pts_m[:, 2] >= z0)
        & (pts_m[:, 2] <= z1)
    )
    return pts_m[keep]


def _classify_pose_hint(extent_mm: np.ndarray, min_z_mm: float) -> str:
    dx, dy, dz = float(extent_mm[0]), float(extent_mm[1]), float(extent_mm[2])
    horiz = max(dx, dy)
    if min_z_mm > 830.0:
        return "elevated_or_held"
    if dz > 1.25 * max(horiz, 1.0) and dz >= 45.0:
        return "upright_tall"
    if horiz > 1.45 * max(dz, 1.0) and min_z_mm <= 790.0:
        return "flat_or_tipped"
    return "compact_or_neutral"


def _ray_plane_fallback(
    mask_224: np.ndarray,
    proj: np.ndarray,
    *,
    table_z_m: float = NOMINAL_TABLE_Z_M,
) -> dict[str, Any] | None:
    """Single-view 3D fallback using bottom-contact tabletop ray + vertical height slice.

    Intersects the 2D mask bottom contact pixel (u_center, v_max) with z = table_z_m to eliminate
    backward perspective depth overshoot on upright objects, then intersects (u_center, v_min)
    with the vertical line at that (x, y) footprint to estimate top_z_mm, center z, and 3D bbox.
    """
    ys, xs = np.nonzero(mask_224 > 0)
    if len(xs) == 0:
        return None

    # Use bottom contact strip for accurate tabletop footpoint (u_bot, v_max) instead of elevated centroid.
    v_max = float(ys.max())
    v_min = float(np.percentile(ys, 3))
    bot_strip = ys >= np.percentile(ys, 92)
    u_center = float(np.median(xs[bot_strip])) if np.any(bot_strip) else float(np.median(xs))
    v_mid = 0.5 * (v_min + v_max)
    u_min = float(np.percentile(xs, 5))
    u_max = float(np.percentile(xs, 95))

    pts_uv = np.array(
        [
            [u_center, v_max],  # 0: bottom tabletop contact pixel
            [u_center, v_min],  # 1: top pixel vertically above contact
            [u_min, v_mid],     # 2: left extent
            [u_max, v_mid],     # 3: right extent
            [float(np.median(xs)), float(np.median(ys))],  # 4: centroid fallback
        ],
        dtype=np.float64,
    )
    cam_c, dirs = _pixel_rays(proj, pts_uv)

    (tx0, tx1), (ty0, ty1) = TABLETOP_CLAMP_XY_M
    (_, _), (_, _), (z0, z1) = WORKSPACE_BOUNDS_M
    est_center = None
    top_z_m = None
    min_xyz_m = None
    max_xyz_m = None
    extent_m = np.array([0.05, 0.05, 0.05], dtype=np.float64)

    d_bot = dirs[0]
    if d_bot[2] < -0.05:
        t_bot = (table_z_m - cam_c[2]) / d_bot[2]
        if 0.08 <= t_bot <= 2.2:
            p_bot = cam_c + t_bot * d_bot
            # Clamp tabletop footpoint to physical table footprint to prevent off-table depth overshoot.
            bx = float(np.clip(p_bot[0], tx0, tx1))
            by = float(np.clip(p_bot[1], ty0, ty1))
            foot_xy = np.array([bx, by], dtype=np.float64)
            horiz_vec = foot_xy - cam_c[:2]
            r_xy = float(np.linalg.norm(horiz_vec))
            if r_xy > 0.05:
                u_xy = horiz_vec / r_xy
                denom_top = float(np.dot(dirs[1, :2], u_xy))
                if denom_top > 0.05:
                    p_top = cam_c + (r_xy / denom_top) * dirs[1]
                    top_z_m = float(np.clip(p_top[2], table_z_m + 0.025, min(z1, table_z_m + 0.42)))
                else:
                    top_z_m = table_z_m + 0.07
                p_left = cam_c + (r_xy / max(0.05, float(np.dot(dirs[2, :2], u_xy)))) * dirs[2]
                p_right = cam_c + (r_xy / max(0.05, float(np.dot(dirs[3, :2], u_xy)))) * dirs[3]
                w_span = float(np.clip(np.linalg.norm(p_right[:2] - p_left[:2]), 0.025, 0.35))
                dz = max(0.025, top_z_m - table_z_m)
                center_z = float(np.clip(table_z_m + 0.5 * dz, table_z_m + 0.015, z1))
                est_center = np.array([bx, by, center_z], dtype=np.float64)
                extent_m = np.array([w_span, w_span, dz], dtype=np.float64)
                min_xyz_m = np.array([bx - 0.5 * w_span, by - 0.5 * w_span, table_z_m], dtype=np.float64)
                max_xyz_m = np.array([bx + 0.5 * w_span, by + 0.5 * w_span, top_z_m], dtype=np.float64)

    # Backup for grazing / horizontal wrist views: intersect centroid ray with z = table_z_m + 0.03m and clamp.
    if est_center is None:
        d_mid = dirs[4]
        if abs(d_mid[2]) > 0.05:
            t_mid = (table_z_m + 0.030 - cam_c[2]) / d_mid[2]
            if 0.08 <= t_mid <= 2.2:
                p_mid = cam_c + t_mid * d_mid
                bx = float(np.clip(p_mid[0], tx0, tx1))
                by = float(np.clip(p_mid[1], ty0, ty1))
                cz = float(np.clip(p_mid[2], table_z_m + 0.02, z1))
                est_center = np.array([bx, by, cz], dtype=np.float64)
                top_z_m = float(min(z1, cz + 0.03))
                extent_m = np.array([0.06, 0.06, 0.06], dtype=np.float64)
                min_xyz_m = np.array([bx - 0.03, by - 0.03, table_z_m], dtype=np.float64)
                max_xyz_m = np.array([bx + 0.03, by + 0.03, top_z_m], dtype=np.float64)

    if est_center is None:
        return None

    xyz_mm = (est_center * 1000.0).round(1)
    ext_mm = (extent_m * 1000.0).round(1)
    min_mm = (min_xyz_m * 1000.0).round(1)
    max_mm = (max_xyz_m * 1000.0).round(1)
    top_z_mm = round(float(top_z_m * 1000.0), 1)
    return {
        "status": "single_view_plane_est",
        "xyz_mm": xyz_mm.tolist(),
        "min_xyz_mm": min_mm.tolist(),
        "max_xyz_mm": max_mm.tolist(),
        "extent_mm": ext_mm.tolist(),
        "top_z_mm": top_z_mm,
        "pose_hint": _classify_pose_hint(ext_mm, float(min_mm[2])),
        "hull_points": 0,
    }


def _reprojection_check(
    xyz_m: np.ndarray,
    projections: dict[str, np.ndarray],
    raw_masks: dict[str, np.ndarray],
    dilated_masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Measure consistency of a 3D point against contributing 2D masks (purely public)."""
    in_raw = 0
    in_dil = 0
    per_view_dist_px: dict[str, float] = {}
    pts = xyz_m.reshape(1, 3)
    for cam, mask in raw_masks.items():
        u, v, vz = _project_points(projections[cam], pts)
        if not vz[0]:
            per_view_dist_px[cam] = 999.0
            continue
        ui, vi = int(round(float(u[0]))), int(round(float(v[0])))
        if 0 <= ui < MASK_SIZE and 0 <= vi < MASK_SIZE:
            if mask[vi, ui] > 0:
                in_raw += 1
                in_dil += 1
                per_view_dist_px[cam] = 0.0
            else:
                if dilated_masks[cam][vi, ui] > 0:
                    in_dil += 1
                ys, xs = np.nonzero(mask > 0)
                if len(xs) > 0:
                    d = float(np.min(np.hypot(xs - u[0], ys - v[0])))
                else:
                    d = 999.0
                per_view_dist_px[cam] = round(d, 2)
        else:
            per_view_dist_px[cam] = 999.0
    n_views = max(1, len(raw_masks))
    return {
        "views_checked": len(raw_masks),
        "in_raw_mask_views": in_raw,
        "in_dilated_mask_views": in_dil,
        "max_mask_dist_px": round(max(per_view_dist_px.values()) if per_view_dist_px else 999.0, 2),
        "per_view_dist_px": per_view_dist_px,
    }


def visual_hull_localize_target(
    per_cam_instances: dict[str, list[dict[str, Any]]],
    projections: dict[str, np.ndarray],
    left_ee_mm: np.ndarray,
    right_ee_mm: np.ndarray,
    *,
    dilate_radius_px: int = DILATE_RADIUS_PX,
    depth_step_m: float = 0.010,
    max_rays: int = 256,
) -> dict[str, Any]:
    """Build multi-instance 3D Visual Hull locations from multi-view SAM3 masks."""
    # Unpack masks once per camera.
    unpacked: dict[str, list[tuple[dict[str, Any], np.ndarray, np.ndarray]]] = {}
    for cam in CAMERAS:
        items = []
        for inst in per_cam_instances.get(cam, []):
            m = unpack_mask_224(inst["mask_packed"])
            items.append((inst, m, _dilate_mask(m, dilate_radius_px)))
        unpacked[cam] = items

    # Choose primary anchor view: head_camera preferred; else highest-scoring wrist camera.
    if unpacked["head_camera"]:
        primary_cam = "head_camera"
    else:
        avail = [(cam, unpacked[cam][0][0]["score"]) for cam in ("left_camera", "right_camera") if unpacked[cam]]
        if not avail:
            return {"status": "not_detected", "instances": []}
        avail.sort(key=lambda x: -x[1])
        primary_cam = avail[0][0]

    depths = np.arange(0.12, 1.56, depth_step_m, dtype=np.float64)
    cam_centers = {c: _camera_center(projections[c]) for c in CAMERAS}
    other_cams = [c for c in CAMERAS if c != primary_cam and unpacked[c]]

    out_instances: list[dict[str, Any]] = []
    for inst, p_mask, p_dil in unpacked[primary_cam]:
        uv = _sample_mask_pixels(p_mask, max_rays=max_rays)
        cam_c0, dirs0 = _pixel_rays(projections[primary_cam], uv)
        # Candidate 3D cone points: (N_rays * N_depths, 3)
        cand = cam_c0[None, None, :] + dirs0[:, None, :] * depths[None, :, None]
        cand = _filter_workspace(cand.reshape(-1, 3))

        # Match against each secondary camera's instances via ray carving.
        per_sec_best: dict[str, tuple[np.ndarray, dict[str, Any], np.ndarray, np.ndarray]] = {}
        if len(cand) > 0:
            for sec_cam in other_cams:
                u_s, v_s, vz_s = _project_points(projections[sec_cam], cand)
                ui = np.rint(u_s).astype(np.int32)
                vi = np.rint(v_s).astype(np.int32)
                in_img = vz_s & (ui >= 0) & (ui < MASK_SIZE) & (vi >= 0) & (vi < MASK_SIZE)
                if not np.any(in_img):
                    continue
                valid_idx = np.nonzero(in_img)[0]
                ui_v = ui[valid_idx]
                vi_v = vi[valid_idx]

                best_choice = None
                for s_inst, s_mask, s_dil in unpacked[sec_cam]:
                    hit = s_dil[vi_v, ui_v] > 0
                    hit_idx = valid_idx[hit]
                    if len(hit_idx) < 3:
                        continue
                    pts = cand[hit_idx]
                    med = np.median(pts, axis=0)
                    v0 = med - cam_centers[primary_cam]
                    v1 = med - cam_centers[sec_cam]
                    cos_a = float(np.dot(v0, v1) / max(1e-9, np.linalg.norm(v0) * np.linalg.norm(v1)))
                    ang = float(np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0))))
                    if ang < MIN_RAY_ANGLE_DEG:
                        continue
                    # Score candidate secondary match: prefer more support points & higher mask confidence.
                    rank_val = len(pts) * (0.5 + s_inst["score"])
                    if best_choice is None or rank_val > best_choice[0]:
                        best_choice = (rank_val, hit_idx, s_inst, s_mask, s_dil)
                if best_choice is not None:
                    per_sec_best[sec_cam] = (best_choice[1], best_choice[2], best_choice[3], best_choice[4])

        carved_pts = None
        used_cams = [primary_cam]
        contrib_raw = {primary_cam: p_mask}
        contrib_dil = {primary_cam: p_dil}

        if len(per_sec_best) == 2:
            c1, c2 = list(per_sec_best.keys())
            inter_idx = np.intersect1d(per_sec_best[c1][0], per_sec_best[c2][0], assume_unique=True)
            if len(inter_idx) >= 5:
                carved_pts = cand[inter_idx]
                used_cams = [primary_cam, c1, c2]
                contrib_raw[c1], contrib_dil[c1] = per_sec_best[c1][2], per_sec_best[c1][3]
                contrib_raw[c2], contrib_dil[c2] = per_sec_best[c2][2], per_sec_best[c2][3]

        if carved_pts is None and per_sec_best:
            # Pick secondary view with largest consistent carved cluster.
            best_cam = max(per_sec_best.keys(), key=lambda c: len(per_sec_best[c][0]))
            carved_pts = cand[per_sec_best[best_cam][0]]
            used_cams = [primary_cam, best_cam]
            contrib_raw[best_cam], contrib_dil[best_cam] = per_sec_best[best_cam][2], per_sec_best[best_cam][3]

        base_entry: dict[str, Any] = {
            "instance_id": inst["instance_id"],
            "primary_view": primary_cam,
            "score": inst["score"],
            "bbox_2d": inst["bbox_2d"],
            "centroid_2d": inst["centroid_2d"],
            "mask_pixels": inst["mask_pixels"],
        }

        if carved_pts is not None and len(carved_pts) >= 3:
            pts_mm = carved_pts * 1000.0
            p05 = np.percentile(pts_mm, 5, axis=0)
            p95 = np.percentile(pts_mm, 95, axis=0)
            xyz_mm = np.median(pts_mm, axis=0).round(1)
            extent_mm = np.maximum(p95 - p05, 5.0).round(1)
            min_xyz_mm = p05.round(1)
            max_xyz_mm = p95.round(1)
            top_z_mm = round(float(p95[2]), 1)
            min_z_mm = round(float(p05[2]), 1)
            reproj = _reprojection_check(xyz_mm / 1000.0, projections, contrib_raw, contrib_dil)
            base_entry.update(
                status="cross_view_visual_hull",
                views_used=used_cams,
                world_xyz_mm=xyz_mm.tolist(),
                min_xyz_mm=min_xyz_mm.tolist(),
                max_xyz_mm=max_xyz_mm.tolist(),
                extent_mm=extent_mm.tolist(),
                top_z_mm=top_z_mm,
                pose_hint=_classify_pose_hint(extent_mm, min_z_mm),
                hull_points=int(len(carved_pts)),
                reproj_consistency=reproj,
                rel_left_mm=(xyz_mm - left_ee_mm).round(1).tolist(),
                rel_right_mm=(xyz_mm - right_ee_mm).round(1).tolist(),
            )
        else:
            fb = _ray_plane_fallback(p_mask, projections[primary_cam])
            if fb is not None:
                xyz_mm = np.asarray(fb["xyz_mm"], dtype=float)
                reproj = _reprojection_check(xyz_mm / 1000.0, projections, {primary_cam: p_mask}, {primary_cam: p_dil})
                base_entry.update(
                    status=fb["status"],
                    views_used=[primary_cam],
                    world_xyz_mm=fb["xyz_mm"],
                    min_xyz_mm=fb["min_xyz_mm"],
                    max_xyz_mm=fb["max_xyz_mm"],
                    extent_mm=fb["extent_mm"],
                    top_z_mm=fb["top_z_mm"],
                    pose_hint=fb["pose_hint"],
                    hull_points=0,
                    reproj_consistency=reproj,
                    rel_left_mm=(xyz_mm - left_ee_mm).round(1).tolist(),
                    rel_right_mm=(xyz_mm - right_ee_mm).round(1).tolist(),
                )
            else:
                base_entry.update(status="single_view_unlocalized", views_used=[primary_cam])

        out_instances.append(base_entry)

    statuses = [x["status"] for x in out_instances]
    if "cross_view_visual_hull" in statuses:
        overall = "cross_view_visual_hull"
    elif "single_view_plane_est" in statuses:
        overall = "single_view_plane_est"
    else:
        overall = "single_view_unlocalized"

    result: dict[str, Any] = {
        "status": overall,
        "instance_count": len(out_instances),
        "instances": out_instances,
    }
    # Convenience top-level fields from instance 0 when localized.
    for inst in out_instances:
        if "world_xyz_mm" in inst:
            result["world_xyz_mm"] = inst["world_xyz_mm"]
            result["min_xyz_mm"] = inst.get("min_xyz_mm")
            result["max_xyz_mm"] = inst.get("max_xyz_mm")
            result["extent_mm"] = inst["extent_mm"]
            result["top_z_mm"] = inst["top_z_mm"]
            result["pose_hint"] = inst["pose_hint"]
            result["rel_left_mm"] = inst["rel_left_mm"]
            result["rel_right_mm"] = inst["rel_right_mm"]
            break
    return result


def decode_grounding_core(
    raw_result: dict[str, Any],
    snapshot: dict[str, Any],
    targets: list[str],
) -> dict[str, Any]:
    """Decode worker masks into multi-instance 3D Visual Hull / tabletop-plane coordinates."""
    left_ee_mm = np.asarray(snapshot["robot"]["left_ee_xyz_mm"], dtype=float)
    right_ee_mm = np.asarray(snapshot["robot"]["right_ee_xyz_mm"], dtype=float)
    projections = snapshot["projection"]
    detections = raw_result.get("detections") or {}
    query_meta = raw_result.get("query_meta") or {}

    out: dict[str, Any] = {}
    for q in targets:
        per_cam = detections.get(q) or {}
        entry = visual_hull_localize_target(per_cam, projections, left_ee_mm, right_ee_mm)
        meta = query_meta.get(q) or {}
        if meta.get("fallback_from_part"):
            entry["fallback_from_part"] = True
            entry["parent_query"] = meta.get("parent_query")
            for inst in entry.get("instances") or []:
                inst["fallback_from_part"] = True
                inst["parent_query"] = meta.get("parent_query")
        if meta.get("low_confidence_fallback"):
            entry["low_confidence_fallback"] = True
        out[q] = entry
    return out


class OpenVocabGrounderCore:
    """Isolated multi-instance SAM3 worker process (never mutates v2.0 grounder)."""

    def __init__(self, log_folder: Path, *, gpu_id: int | None = None) -> None:
        log_folder = Path(log_folder)
        log_folder.mkdir(parents=True, exist_ok=True)
        self.log = (log_folder / "sam3_grounder_core.log").open("ab")
        env = dict(os.environ, PYTHONPATH=str(RETRY_ROOT))
        if gpu_id is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        self.child = subprocess.Popen(
            [str(SAM_PYTHON), "-u", str(Path(__file__).resolve())],
            cwd=str(RETRY_ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
        )
        try:
            ready = pickle.load(self.child.stdout)
            if not ready.get("ready"):
                raise RuntimeError(f"SAM3 core worker failed to initialize: {ready}")
        except BaseException:
            self.close()
            raise

    def query(
        self,
        targets: list[str],
        images_dict: dict[str, np.ndarray],
        *,
        min_score: float = MIN_SCORE_CORE,
        max_instances: int = MAX_INSTANCES,
    ) -> dict[str, Any]:
        clean = [sanitize_phrase_core(t) for t in targets]
        req = {
            "mode": "ground_core",
            "targets": clean,
            "images": [np.asarray(images_dict[c], dtype=np.uint8) for c in CAMERAS],
            "min_score": float(min_score),
            "max_instances": int(max_instances),
        }
        pickle.dump(req, self.child.stdin, protocol=5)
        self.child.stdin.flush()
        result = pickle.load(self.child.stdout)
        if "error" in result:
            raise RuntimeError("SAM3 core worker error: " + str(result["error"]))
        return result

    def close(self) -> None:
        if self.child.poll() is None:
            self.child.terminate()
            try:
                self.child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.child.kill()
                self.child.wait()
        self.log.close()

    def __enter__(self) -> "OpenVocabGrounderCore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _worker_main() -> None:
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    if not SAM3_WEIGHTS.is_file():
        raise FileNotFoundError(SAM3_WEIGHTS)
    pipe = sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        model = build_sam3_image_model(checkpoint_path=str(SAM3_WEIGHTS), load_from_HF=False)
        processor = Sam3Processor(model, confidence_threshold=SAM3_INTERNAL_THRESH)
    pickle.dump({"ready": True, "checkpoint": str(SAM3_WEIGHTS), "version": "core"}, pipe)
    pipe.flush()

    while True:
        try:
            req = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        t0 = perf_counter()
        try:
            targets = list(req["targets"])
            images = req["images"]
            min_score = float(req.get("min_score", MIN_SCORE_CORE))
            max_inst = int(req.get("max_instances", MAX_INSTANCES))
            detections: dict[str, dict[str, list[dict[str, Any]]]] = {t: {} for t in targets}
            query_meta: dict[str, dict[str, Any]] = {}
            with contextlib.redirect_stdout(sys.stderr), torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                cam_states = {}
                for cam, img in zip(CAMERAS, images):
                    state = processor.set_image(Image.fromarray(np.asarray(img, dtype=np.uint8)))
                    cam_states[cam] = state
                    for target in targets:
                        phrase = sanitize_phrase_core(target).replace("_", " ")
                        state = processor.set_text_prompt(phrase, state)
                        detections[target][cam] = extract_top_instances(
                            state, min_score=min_score, max_instances=max_inst
                        )
                # Task agnostic fallback when primary query returns zero masks across all 3 views:
                # 1) Strip part suffix -> retry parent noun at min_score (then occluded threshold 0.12 if needed).
                # 2) If still empty (heavy arm occlusion), retry primary phrase at occluded threshold 0.12 (Top-1).
                for target in targets:
                    if not any(detections[target].get(c) for c in CAMERAS):
                        phrase = sanitize_phrase_core(target).replace("_", " ")
                        parent = extract_parent_noun(phrase)
                        if parent is not None:
                            for thr, low_flag in ((min_score, False), (FALLBACK_MIN_SCORE_CORE, True)):
                                for cam in CAMERAS:
                                    st = processor.set_text_prompt(parent, cam_states[cam])
                                    detections[target][cam] = extract_top_instances(
                                        st, min_score=thr, max_instances=1 if low_flag else max_inst
                                    )
                                if any(detections[target].get(c) for c in CAMERAS):
                                    query_meta[target] = {
                                        "fallback_from_part": True,
                                        "parent_query": parent,
                                        "low_confidence_fallback": low_flag,
                                    }
                                    break
                        if not any(detections[target].get(c) for c in CAMERAS) and min_score > FALLBACK_MIN_SCORE_CORE:
                            for cam in CAMERAS:
                                st = processor.set_text_prompt(phrase, cam_states[cam])
                                detections[target][cam] = extract_top_instances(
                                    st, min_score=FALLBACK_MIN_SCORE_CORE, max_instances=1
                                )
                            if any(detections[target].get(c) for c in CAMERAS):
                                query_meta[target] = {
                                    "fallback_from_part": False,
                                    "low_confidence_fallback": True,
                                }
            resp = {
                "detections": detections,
                "query_meta": query_meta,
                "backend": "local_sam3_core",
                "generation_seconds": round(perf_counter() - t0, 4),
            }
        except Exception as exc:
            resp = {"detections": {}, "backend": "local_sam3_core", "error": repr(exc)}
        pickle.dump(resp, pipe, protocol=5)
        pipe.flush()


if __name__ == "__main__":
    _worker_main()
