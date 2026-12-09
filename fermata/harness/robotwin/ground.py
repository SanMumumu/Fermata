"""Fermata harness Grounding: Calibrated Metric Depth Backprojection + Multi-View Visual Hull + 1.8x Zoom Crops.

Fuses Mechanism 1 (per-frame calibrated metric depth + dynamic tabletop plane z_table_hat)
with multi-view Visual Hull carving so BOTH multi-view and single-view detections obtain accurate
world-frame 3D centroids, top_z_mm, mid_height_z_mm, bbox extents, and 2D principal orientation.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from fermata.harness.robotwin.embodiment import ALOHA_ROBOTWIN, EmbodimentConfig, URDFSphereFK, get_urdf_fk
from fermata.harness.robotwin.metric_depth import (
    calibrate_metric_depth,
    extract_camera_matrices_224,
)
from fermata.harness.robotwin.perception_server import (
    CAMERAS,
    MASK_SIZE,
    SharedPerceptionClient,
    extract_parent_noun,
    unpack_mask_224,
)
from fermata.harness.ground import (
    _classify_pose_hint,
    _ray_plane_fallback,
    sanitize_phrase_core as sanitize_phrase,
    visual_hull_localize_target,
)
from fermata.harness.lite.ground import render_zoom_crop_lite as render_zoom_crop


def _erode_mask(mask_224: np.ndarray, radius_px: int = 2) -> np.ndarray:
    m = (mask_224 > 0).astype(np.uint8)
    k = 2 * int(radius_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    er = cv2.erode(m, kernel)
    return er if int(er.sum()) >= 6 else m


def _classify_color_name(rgb_224: np.ndarray, mask_224: np.ndarray) -> str:
    """Compact generic color hint from eroded mask interior pixels."""
    ys, xs = np.nonzero(mask_224 > 0)
    if len(xs) == 0:
        return "unknown"
    pix = rgb_224[ys, xs].astype(np.float32)
    med = np.median(pix, axis=0)
    r, g, b = float(med[0]), float(med[1]), float(med[2])
    mx, mn = max(r, g, b), min(r, g, b)
    if mx < 55:
        return "dark"
    if mn > 195 and (mx - mn) < 35:
        return "white"
    if (mx - mn) < 28:
        return "gray"
    if r > g + 35 and r > b + 35:
        return "red" if g < 120 else "orange"
    if g > r + 25 and g > b + 25:
        return "green"
    if b > r + 25 and b > g + 25:
        return "blue"
    if r > 150 and g > 140 and b < 100:
        return "yellow"
    return "mixed"


def _backproject_mask_metric_depth(
    mask_224: np.ndarray,
    depth_m: np.ndarray,
    K_head: np.ndarray,
    T_head: np.ndarray,
    est_table_z_m: float,
    *,
    cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
    arm_mask_head: np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Backproject eroded foreground mask pixels using calibrated metric depth into world 3D."""
    er = _erode_mask(mask_224, radius_px=2)
    if arm_mask_head is not None:
        clean = (er > 0) & (arm_mask_head == 0)
        if int(clean.sum()) >= 6:
            er = clean.astype(np.uint8)
    ys, xs = np.nonzero(er > 0)
    if len(xs) < 4:
        return None
    zc = depth_m[ys, xs]
    valid = np.isfinite(zc) & (zc > 0.22) & (zc < 2.20)
    if int(valid.sum()) < 4:
        return None
    ys, xs, zc = ys[valid], xs[valid], zc[valid]

    # Trim extreme depth outliers (background bleed at mask border) via IQR / [10, 90] percentile
    if len(zc) >= 10:
        lo, hi = np.percentile(zc, [10, 90])
        keep = (zc >= lo) & (zc <= hi)
        if int(keep.sum()) >= 4:
            ys, xs, zc = ys[keep], xs[keep], zc[keep]

    K = np.asarray(K_head, dtype=np.float64).reshape(3, 3)
    E = np.asarray(T_head, dtype=np.float64).reshape(-1, 4)[:3]
    R, t = E[:, :3], E[:, 3]
    R_inv = R.T
    cam_origin = -R_inv @ t

    xc = (xs.astype(np.float64) - K[0, 2]) / K[0, 0] * zc
    yc = (ys.astype(np.float64) - K[1, 2]) / K[1, 1] * zc
    pts_cam = np.stack([xc, yc, zc], axis=1)
    pts_w = pts_cam @ R_inv.T + cam_origin[None, :]

    (x0, x1), (y0, y1), (z0, z1) = cfg.workspace_bounds_m
    in_ws = (
        (pts_w[:, 0] >= x0)
        & (pts_w[:, 0] <= x1)
        & (pts_w[:, 1] >= y0)
        & (pts_w[:, 1] <= y1)
        & (pts_w[:, 2] >= max(z0, est_table_z_m - 0.03))
        & (pts_w[:, 2] <= z1)
    )
    pts_w = pts_w[in_ws]
    if len(pts_w) < 4:
        return None

    med_xyz = np.median(pts_w, axis=0)
    p10 = np.percentile(pts_w, 10, axis=0)
    p85 = np.percentile(pts_w, 85, axis=0)
    min_z = max(float(p10[2]), float(est_table_z_m)) if float(p10[2]) < float(est_table_z_m) + 0.025 else float(p10[2])
    top_z = max(min_z + 0.015, float(p85[2]))
    center_z = float(np.clip(med_xyz[2], min_z + 0.006, top_z))
    ext_m = np.maximum(p85 - p10, np.array([0.02, 0.02, max(0.015, top_z - min_z)], dtype=np.float64))

    # 2D XY PCA orientation (useful hint for elongated objects)
    yaw_deg = 0.0
    if len(pts_w) >= 8:
        xy = pts_w[:, :2] - pts_w[:, :2].mean(axis=0, keepdims=True)
        cov = (xy.T @ xy) / max(1, len(xy))
        evals, evecs = np.linalg.eigh(cov)
        if evals[1] > 1.6 * max(evals[0], 1e-8):
            principal = evecs[:, 1]
            yaw_deg = float(np.degrees(np.arctan2(principal[1], principal[0])))

    xyz_mm = (np.array([med_xyz[0], med_xyz[1], center_z], dtype=np.float64) * 1000.0).round(1)
    min_mm = (np.array([p10[0], p10[1], min_z], dtype=np.float64) * 1000.0).round(1)
    max_mm = (np.array([p85[0], p85[1], top_z], dtype=np.float64) * 1000.0).round(1)
    ext_mm = (ext_m * 1000.0).round(1)
    return {
        "status": "calibrated_metric_depth",
        "xyz_mm": xyz_mm.tolist(),
        "min_xyz_mm": min_mm.tolist(),
        "max_xyz_mm": max_mm.tolist(),
        "extent_mm": ext_mm.tolist(),
        "top_z_mm": round(float(top_z * 1000.0), 1),
        "mid_height_z_mm": round(0.5 * (float(min_mm[2]) + float(top_z * 1000.0)), 1),
        "top_center_xyz_mm": [round(float(xyz_mm[0]), 1), round(float(xyz_mm[1]), 1), round(float(top_z * 1000.0), 1)],
        "yaw_deg": round(yaw_deg, 1),
        "pose_hint": _classify_pose_hint(ext_mm, float(min_mm[2])),
        "n_depth_pts": int(len(pts_w)),
    }


def _mask_bottom_contact_rc(mask_packed: Any) -> tuple[float, float] | None:
    """Return (v_max, u_bot) bottom tabletop-contact pixel of a 224x224 binary mask."""
    m = unpack_mask_224(mask_packed)
    ys, xs = np.nonzero(m > 0)
    if len(xs) < 6:
        return None
    v_max = float(ys.max())
    bot_strip = ys >= np.percentile(ys, 90)
    u_bot = float(np.median(xs[bot_strip])) if np.any(bot_strip) else float(np.median(xs))
    return v_max, u_bot


def _collect_stereo_mask_pairs(detections: dict[str, dict[str, list[dict[str, Any]]]]) -> list[tuple[tuple[float, float], str, tuple[float, float]]]:
    """Collect single-instance head+wrist SAM3 centroid & bottom-contact correspondences for stereo triangulation."""
    pairs: list[tuple[tuple[float, float], str, tuple[float, float]]] = []
    for _q, per_cam in detections.items():
        head_insts = per_cam.get("head_camera") or []
        if len(head_insts) != 1:
            continue
        h0 = head_insts[0]
        hc = h0["centroid_2d"]  # [cx, cy] -> (row=cy, col=cx)
        hb = _mask_bottom_contact_rc(h0["mask_packed"]) if "mask_packed" in h0 else None
        for wc in ("left_camera", "right_camera"):
            w_insts = per_cam.get(wc) or []
            if len(w_insts) == 1:
                w0 = w_insts[0]
                wc_c = w0["centroid_2d"]
                pairs.append(((float(hc[1]), float(hc[0])), wc, (float(wc_c[1]), float(wc_c[0]))))
                if hb is not None and "mask_packed" in w0:
                    wb = _mask_bottom_contact_rc(w0["mask_packed"])
                    if wb is not None:
                        pairs.append((hb, wc, wb))
    return pairs


def calibrate_snapshot_depth(
    snapshot: dict[str, Any],
    inv_depth_head: np.ndarray | None,
    *,
    detections: dict[str, dict[str, list[dict[str, Any]]]] | None = None,
    fk: URDFSphereFK | None = None,
    cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
    enable_epipolar_stereo: bool = True,
) -> dict[str, Any]:
    """Run Mechanism 1 calibration for a live public_observe snapshot."""
    if inv_depth_head is None:
        return {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(cfg.nominal_table_z_m),
            "arm_mask_head": None,
            "reason": "no_inv_depth",
        }
    raw_obs = snapshot.get("raw_obs")
    if raw_obs is None:
        return {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(cfg.nominal_table_z_m),
            "arm_mask_head": None,
            "reason": "no_raw_obs",
        }
    cam_mats = {c: extract_camera_matrices_224(raw_obs, c, out_hw=(MASK_SIZE, MASK_SIZE)) for c in CAMERAS}
    qpos_14 = np.asarray(
        snapshot["robot"].get("actual_qpos_14", snapshot["robot"]["qpos_14"]),
        dtype=np.float64,
    )
    stereo_pairs = _collect_stereo_mask_pairs(detections) if detections else None

    # Build combined foreground object mask on head_camera so tabletop RANSAC focuses on clean table surface
    obj_mask = None
    if detections:
        obj_mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
        for per_cam in detections.values():
            for inst in per_cam.get("head_camera") or []:
                m = unpack_mask_224(inst["mask_packed"])
                obj_mask |= m
        if int(obj_mask.sum()) == 0:
            obj_mask = None

    return calibrate_metric_depth(
        inv_depth_head,
        snapshot["images"],
        cam_mats,
        qpos_14,
        fk=fk or get_urdf_fk(cfg),
        cfg=cfg,
        stereo_mask_pairs=stereo_pairs,
        object_mask_head=obj_mask,
        enable_epipolar_stereo=enable_epipolar_stereo,
    )


def decode_grounding(
    raw: dict[str, Any],
    snapshot: dict[str, Any],
    queries: list[str],
    *,
    depth_calib: dict[str, Any] | None = None,
    fk: URDFSphereFK | None = None,
    cfg: EmbodimentConfig = ALOHA_ROBOTWIN,
    max_zoom_crops: int = 2,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Decode SAM3 + calibrated metric depth + Visual Hull -> (targets_dict, zoom_crops, depth_calib)."""
    detections = raw.get("detections") or {}
    query_meta = raw.get("query_meta") or {}
    if depth_calib is None:
        depth_calib = calibrate_snapshot_depth(
            snapshot,
            raw.get("inv_depth_head"),
            detections=detections,
            fk=fk,
            cfg=cfg,
        )

    est_table_z_m = float(depth_calib.get("est_table_z_m", cfg.nominal_table_z_m))
    depth_m = depth_calib.get("depth_m")
    arm_mask_head = depth_calib.get("arm_mask_head")
    raw_obs = snapshot.get("raw_obs")
    K_head, T_head = (
        extract_camera_matrices_224(raw_obs, "head_camera", out_hw=(MASK_SIZE, MASK_SIZE))
        if raw_obs is not None
        else (None, None)
    )

    projections = snapshot["projection"]
    images = snapshot.get("images") or {}
    left_ee = np.asarray(snapshot["robot"]["left_ee_xyz_mm"], dtype=np.float64)
    right_ee = np.asarray(snapshot["robot"]["right_ee_xyz_mm"], dtype=np.float64)

    decoded: dict[str, Any] = {}
    zoom_crops: list[dict[str, Any]] = []

    for q in queries:
        per_cam = detections.get(q, {c: [] for c in CAMERAS})
        vh = visual_hull_localize_target(per_cam, projections, left_ee, right_ee)
        insts_out: list[dict[str, Any]] = []
        head_raw_insts = per_cam.get("head_camera") or []

        for idx, inst in enumerate(vh.get("instances") or []):
            enriched = dict(inst)
            pview = str(enriched.get("primary_view") or "head_camera")
            st = str(enriched.get("status") or "")

            # Match raw mask in primary view (head or wrist) + head_camera mask for color / elevated supplement
            pview_raw_insts = per_cam.get(pview) or []
            p_mask = None
            inst_id_val = enriched.get("instance_id")
            if inst_id_val is not None:
                for raw_i in pview_raw_insts:
                    if raw_i.get("instance_id") == inst_id_val:
                        p_mask = unpack_mask_224(raw_i["mask_packed"])
                        break
            if p_mask is None and idx < len(pview_raw_insts):
                p_mask = unpack_mask_224(pview_raw_insts[idx]["mask_packed"])

            head_mask = p_mask if pview == "head_camera" else None
            if head_mask is None and idx < len(head_raw_insts):
                head_mask = unpack_mask_224(head_raw_insts[idx]["mask_packed"])

            depth_est = None
            if (
                head_mask is not None
                and depth_m is not None
                and K_head is not None
                and T_head is not None
            ):
                depth_est = _backproject_mask_metric_depth(
                    head_mask,
                    depth_m,
                    K_head,
                    T_head,
                    est_table_z_m,
                    cfg=cfg,
                    arm_mask_head=arm_mask_head,
                )

            # Hybrid Stereo-Plane + Monocular Rule:
            #   1. Multi-view Visual Hull (`visual_hull_3d`): keep pure multi-view ray-carved 3D coordinates
            #      (0% monocular depth blending so small/thin tabletop objects preserve 4-6 mm precision).
            #   2. Single-view (`st != "visual_hull_3d"`): prioritize calibrated tabletop plane ray intersection
            #      at `est_table_z_m` across ANY primary camera (`head_camera`, `left_camera`, `right_camera`).
            #   3. Calibrated Depth-Anything-V2 (`depth_est`) is strictly an elevated / suspended articulated
            #      part supplement ONLY when multi-view rays do not intersect AND either ray-plane misses the
            #      tabletop OR the mask bottom is strictly elevated off-table (>= est_table_z_mm + 70 mm) with
            #      enforced physical lower bound z >= est_table_z_mm.
            est_tz_mm = float(est_table_z_m * 1000.0)
            if st not in ("cross_view_visual_hull", "visual_hull_3d"):
                rp_cal = (
                    _ray_plane_fallback(p_mask, projections[pview], table_z_m=est_table_z_m)
                    if (p_mask is not None and pview in projections)
                    else None
                )
                use_elevated_mono = False
                if (
                    depth_est is not None
                    and bool(depth_calib.get("ok"))
                    and int(depth_est.get("n_depth_pts", 0)) >= 20
                    and float(depth_est["xyz_mm"][2]) <= est_tz_mm + 320.0
                ):
                    if rp_cal is None:
                        use_elevated_mono = True
                    elif head_mask is not None and pview == "head_camera":
                        ys_h = np.nonzero(head_mask > 0)[0]
                        if (
                            len(ys_h) > 0
                            and int(ys_h.max()) <= 68
                            and float(depth_est["min_xyz_mm"][2]) >= est_tz_mm + 110.0
                        ):
                            use_elevated_mono = True

                if use_elevated_mono and depth_est is not None:
                    min_xyz = [float(v) for v in depth_est["min_xyz_mm"]]
                    w_xyz_d = [float(v) for v in depth_est["xyz_mm"]]
                    max_xyz = [float(v) for v in depth_est["max_xyz_mm"]]
                    min_xyz[2] = round(max(min_xyz[2], est_tz_mm), 1)
                    w_xyz_d[2] = round(max(w_xyz_d[2], est_tz_mm + 15.0), 1)
                    top_z_d = round(max(float(depth_est["top_z_mm"]), w_xyz_d[2] + 10.0), 1)
                    max_xyz[2] = round(max(max_xyz[2], top_z_d), 1)
                    ext_d = [
                        round(max(20.0, max_xyz[0] - min_xyz[0]), 1),
                        round(max(20.0, max_xyz[1] - min_xyz[1]), 1),
                        round(max(15.0, top_z_d - min_xyz[2]), 1),
                    ]
                    enriched["status"] = "calibrated_metric_depth_elevated"
                    enriched["view_source"] = "head_metric_depth_elevated"
                    enriched["world_xyz_mm"] = [round(v, 1) for v in w_xyz_d]
                    enriched["min_xyz_mm"] = [round(v, 1) for v in min_xyz]
                    enriched["max_xyz_mm"] = [round(v, 1) for v in max_xyz]
                    enriched["extent_mm"] = ext_d
                    enriched["top_z_mm"] = top_z_d
                    enriched["yaw_deg"] = depth_est["yaw_deg"]
                    enriched["pose_hint"] = _classify_pose_hint(np.asarray(ext_d, dtype=np.float64), min_xyz[2])
                elif rp_cal is not None:
                    enriched["status"] = "calibrated_table_plane"
                    enriched["view_source"] = f"{pview}_calibrated_plane"
                    enriched["world_xyz_mm"] = rp_cal["xyz_mm"]
                    enriched["min_xyz_mm"] = rp_cal["min_xyz_mm"]
                    enriched["max_xyz_mm"] = rp_cal["max_xyz_mm"]
                    enriched["extent_mm"] = rp_cal["extent_mm"]
                    enriched["top_z_mm"] = rp_cal["top_z_mm"]
                    if depth_est is not None:
                        enriched["yaw_deg"] = depth_est["yaw_deg"]
                    enriched["pose_hint"] = rp_cal["pose_hint"]
            else:
                # Multi-view Visual Hull: preserve exact ray-carved 3D geometry without monocular smoothing!
                enriched["view_source"] = "+".join(enriched.get("views_used") or ["multi_view"])
                if depth_est is not None:
                    enriched["yaw_deg"] = depth_est["yaw_deg"]

            w_xyz = enriched.get("world_xyz_mm")
            min_xyz = enriched.get("min_xyz_mm")
            top_z = enriched.get("top_z_mm")
            if w_xyz is not None:
                w_arr = np.asarray(w_xyz, dtype=np.float64)
                enriched["rel_left_mm"] = (w_arr - left_ee).round(1).tolist()
                enriched["rel_right_mm"] = (w_arr - right_ee).round(1).tolist()
                if top_z is not None:
                    if min_xyz is not None:
                        enriched["mid_height_z_mm"] = round(0.5 * (float(min_xyz[2]) + float(top_z)), 1)
                    else:
                        enriched["mid_height_z_mm"] = round(float(w_arr[2]), 1)
                    enriched["top_center_xyz_mm"] = [
                        round(float(w_arr[0]), 1),
                        round(float(w_arr[1]), 1),
                        round(float(top_z), 1),
                    ]
            if head_mask is not None and "head_camera" in images:
                enriched["color"] = _classify_color_name(images["head_camera"], head_mask)
            insts_out.append(enriched)

        status_q = "ok" if insts_out else "not_detected"
        decoded[q] = {
            "status": status_q,
            "instances": insts_out,
            "query_meta": query_meta.get(q, {"requested_phrase": q, "effective_phrase": q}),
        }

        if len(zoom_crops) < int(max_zoom_crops) and insts_out:
            best_inst = insts_out[0]
            pview = str(best_inst.get("primary_view") or "head_camera")
            bbox = best_inst.get("bbox_2d")
            if pview in images and isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                zoom_crops.append(
                    {
                        "query": q,
                        "primary_view": pview,
                        "bbox_2d": [round(float(v), 1) for v in bbox],
                        "crop_rgb": render_zoom_crop(images[pview], list(bbox), expand=1.8),
                    }
                )

    return decoded, zoom_crops, depth_calib


__all__ = [
    "CAMERAS",
    "SharedPerceptionClient",
    "calibrate_snapshot_depth",
    "decode_grounding",
    "extract_parent_noun",
    "render_zoom_crop",
    "sanitize_phrase",
]
