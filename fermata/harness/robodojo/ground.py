"""RoboDojo harness Grounding: Geometry-First Hybrid Stereo/Visual-Hull + Calibrated Plane + Elevated Depth + 1.8x Crops.

Follows the exact verified Fermata harness Geometry-First Hybrid rule:
  1. Multi-View Stereo / Visual Hull Triangulation (`cam_head` + wrist ray intersection, RMS < 35 mm):
     preserves sub-centimeter geometric accuracy on small/thin objects without monocular smoothing.
  2. Single-View Calibrated Tabletop Plane Ray Intersection at `est_table_z_m`:
     accurate for tabletop objects while dynamically adapting to table/conveyor/riser heights.
  3. Calibrated Depth-Anything-V2 Backprojection strictly as an Elevated / Suspended Supplement:
     only activated when multi-view rays do not intersect AND either ray-plane misses the table OR the
     foreground mask is clearly elevated off the calibrated tabletop (enforcing z >= est_table_z_m).
  4. High-Resolution 1.8x Expanded Local Crops (448x448 output from native 640x480 RGB) + color/size hints.
"""

from __future__ import annotations

import re
from typing import Any

import cv2
import numpy as np

from fermata.harness.robodojo.embodiment import (
    ARX_X5_ROBODOJO,
    DualARXSphereFK,
    EmbodimentConfigDojo,
)
from fermata.harness.robodojo.metric_depth import (
    calibrate_metric_depth_dojo,
)
from fermata.harness.robodojo.perception_server import (
    DOJO_CAMERAS,
    MASK_SIZE,
    PerceptionClientDojo,
    unpack_mask_224,
)


def sanitize_phrase_dojo(phrase: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9\s\-]", " ", str(phrase or "").replace("_", " "))
    clean = re.sub(r"\s+", " ", clean).strip().lower()
    if not clean or len(clean) < 2:
        raise ValueError(f"Invalid empty grounding phrase: {phrase!r}")
    return clean[:80]


def _erode_mask(mask_224: np.ndarray, radius_px: int = 2) -> np.ndarray:
    m = (mask_224 > 0).astype(np.uint8)
    k = 2 * int(radius_px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    er = cv2.erode(m, kernel)
    return er if int(er.sum()) >= 6 else m


def _classify_color_name(rgb: np.ndarray, mask_224: np.ndarray) -> str:
    """Compact generic color hint from eroded mask interior pixels."""
    if rgb.shape[:2] != (MASK_SIZE, MASK_SIZE):
        rgb_s = cv2.resize(np.asarray(rgb, dtype=np.uint8), (MASK_SIZE, MASK_SIZE), interpolation=cv2.INTER_AREA)
    else:
        rgb_s = np.asarray(rgb, dtype=np.uint8)
    er = _erode_mask(mask_224, radius_px=1)
    ys, xs = np.nonzero(er > 0)
    if len(xs) == 0:
        return "unknown"
    pix = rgb_s[ys, xs].astype(np.float32)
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


def _mask_bottom_contact_rc(mask_packed: Any) -> tuple[float, float] | None:
    m = unpack_mask_224(mask_packed)
    ys, xs = np.nonzero(m > 0)
    if len(xs) < 6:
        return None
    v_max = float(ys.max())
    bot_strip = ys >= np.percentile(ys, 90)
    u_bot = float(np.median(xs[bot_strip])) if np.any(bot_strip) else float(np.median(xs))
    return v_max, u_bot


def _collect_stereo_mask_pairs(
    detections: dict[str, dict[str, list[dict[str, Any]]]]
) -> list[tuple[tuple[float, float], str, tuple[float, float]]]:
    pairs: list[tuple[tuple[float, float], str, tuple[float, float]]] = []
    for _q, per_cam in detections.items():
        head_insts = per_cam.get("cam_head") or []
        if len(head_insts) != 1:
            continue
        h0 = head_insts[0]
        hc = h0["centroid_2d"]  # [cx, cy] at 224x224
        hb = _mask_bottom_contact_rc(h0["mask_packed"]) if "mask_packed" in h0 else None
        for wc in ("cam_left_wrist", "cam_right_wrist"):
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


def render_zoom_crop_18x(
    rgb_native: np.ndarray,
    bbox_xyxy: list[float],
    *,
    expand: float = 1.8,
    out_size: tuple[int, int] = (448, 448),
    min_crop_px: int = 96,
) -> np.ndarray:
    """Render an expanded 1.8x high-resolution square crop (448x448) from native 640x480 RGB with cyan center '+'."""
    h, w = rgb_native.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    side = max(float(min_crop_px), float(expand) * max(x1 - x0, y1 - y0, 32.0))
    side = min(side, float(min(w, h)))
    half = 0.5 * side
    ix0 = int(round(max(0.0, min(float(w) - side, cx - half))))
    iy0 = int(round(max(0.0, min(float(h) - side, cy - half))))
    ix1 = min(w, max(ix0 + 16, int(round(ix0 + side))))
    iy1 = min(h, max(iy0 + 16, int(round(iy0 + side))))
    crop = np.ascontiguousarray(rgb_native[iy0:iy1, ix0:ix1])
    resized = cv2.resize(crop, out_size, interpolation=cv2.INTER_CUBIC)
    px = int(round((cx - ix0) * out_size[0] / max(1.0, float(ix1 - ix0))))
    py = int(round((cy - iy0) * out_size[1] / max(1.0, float(iy1 - iy0))))
    px = max(0, min(out_size[0] - 1, px))
    py = max(0, min(out_size[1] - 1, py))
    cv2.line(resized, (max(0, px - 14), py), (min(out_size[0] - 1, px + 14), py), (0, 255, 255), 2)
    cv2.line(resized, (px, max(0, py - 14)), (px, min(out_size[1] - 1, py + 14)), (0, 255, 255), 2)
    return resized


def _backproject_mask_metric_depth(
    mask_224: np.ndarray,
    depth_m: np.ndarray,
    K_head: np.ndarray,
    T_head: np.ndarray,
    est_table_z_m: float,
    *,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    arm_mask_head: np.ndarray | None = None,
) -> dict[str, Any] | None:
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

    xc = (xs.astype(np.float64) + 0.5 - K[0, 2]) / K[0, 0] * zc
    yc = (ys.astype(np.float64) + 0.5 - K[1, 2]) / K[1, 1] * zc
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
        "xyz_mm": xyz_mm.tolist(),
        "min_xyz_mm": min_mm.tolist(),
        "max_xyz_mm": max_mm.tolist(),
        "extent_mm": ext_mm.tolist(),
        "top_z_mm": round(float(top_z * 1000.0), 1),
        "mid_height_z_mm": round(0.5 * (float(min_mm[2]) + float(top_z * 1000.0)), 1),
        "top_center_xyz_mm": [round(float(xyz_mm[0]), 1), round(float(xyz_mm[1]), 1), round(float(top_z * 1000.0), 1)],
        "yaw_deg": round(yaw_deg, 1),
        "n_depth_pts": int(len(pts_w)),
    }


def _estimate_plane_bbox_extents_mm(
    kin: Any,
    cam_name: str,
    bbox_xyxy: list[float],
    T_cam: np.ndarray,
    plane_z_m: float,
) -> list[float]:
    """Estimate XY extent in mm on the calibrated plane from 2D bbox corners."""
    x0, y0, x1, y1 = [float(v) for v in bbox_xyxy]
    pts = []
    for u, v in ((x0, y0), (x1, y0), (x0, y1), (x1, y1)):
        p = kin.intersect_pixel_with_plane_z(cam_name, u, v, T_cam, plane_z_m=plane_z_m)
        if p is not None:
            pts.append(p)
    if len(pts) < 2:
        return [40.0, 40.0, 35.0]
    arr = np.stack(pts, axis=0)
    dx = float(np.clip((arr[:, 0].max() - arr[:, 0].min()) * 1000.0, 15.0, 350.0))
    dy = float(np.clip((arr[:, 1].max() - arr[:, 1].min()) * 1000.0, 15.0, 350.0))
    return [round(dx, 1), round(dy, 1), 35.0]


class DojoGrounder:
    """RoboDojo harness perception & 3D localization module (pure RGB + FK + calibrated metric depth)."""

    def __init__(
        self,
        fk: DualARXSphereFK,
        *,
        perception: PerceptionClientDojo | None = None,
        cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    ) -> None:
        self.fk = fk
        self.kin = fk.kin
        self.perception = perception
        self.cfg = cfg

    def perceive_and_localize(
        self,
        cam_images: dict[str, np.ndarray],
        queries: list[str],
        *,
        qpos14: np.ndarray,
        ee_pose: dict[str, np.ndarray] | None = None,
        plane_z_mm: float | None = None,
        depth_calib: dict[str, Any] | None = None,
        max_zoom_crops: int = 2,
        need_depth: bool = True,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        """Run SAM3 + calibrated metric depth + geometry-first hybrid localization -> (targets, crops, depth_calib)."""
        clean_queries: list[str] = []
        for q in queries:
            try:
                clean_queries.append(sanitize_phrase_dojo(q))
            except ValueError:
                continue

        if self.perception is None:
            fallback_calib = depth_calib or {
                "ok": False,
                "depth_m": None,
                "est_table_z_m": float(self.cfg.nominal_table_z_m),
                "arm_mask_head": None,
                "reason": "no_perception_client",
            }
            return {q: {"count": 0, "instances": []} for q in clean_queries}, [], fallback_calib

        raw = self.perception.perceive(clean_queries, cam_images, need_depth=need_depth)
        detections = raw.get("detections") or {}

        if depth_calib is None:
            stereo_pairs = _collect_stereo_mask_pairs(detections)
            obj_mask = np.zeros((MASK_SIZE, MASK_SIZE), dtype=np.uint8)
            for per_cam in detections.values():
                for inst in per_cam.get("cam_head") or []:
                    if "mask_packed" in inst:
                        obj_mask |= unpack_mask_224(inst["mask_packed"])
            depth_calib = calibrate_metric_depth_dojo(
                raw.get("inv_depth_head"),
                cam_images,
                qpos14,
                fk=self.fk,
                ee_pose=ee_pose,
                cfg=self.cfg,
                stereo_mask_pairs=stereo_pairs,
                object_mask_head=obj_mask if int(obj_mask.sum()) > 0 else None,
                enable_plane_sweep=True,
            )

        est_table_z_m = float(depth_calib.get("est_table_z_m", self.cfg.nominal_table_z_m))
        est_tz_mm = est_table_z_m * 1000.0
        # Default grasp contact plane slightly above tabletop (or explicit caller plane_z_mm)
        plane_z_m = (est_table_z_m + 0.016) if plane_z_mm is None else float(plane_z_mm) / 1000.0
        depth_m = depth_calib.get("depth_m")
        arm_mask_head = depth_calib.get("arm_mask_head")
        cam_mats_224 = depth_calib.get("cam_mats_224") or {}
        K_head_224, T_head_224 = cam_mats_224.get("cam_head", (None, None))

        T_cams = {
            cn: self.kin.camera_T_world_opt(cn, qpos14=qpos14, ee_pose=ee_pose)
            for cn in DOJO_CAMERAS
            if cn in cam_images and cam_images[cn] is not None
        }

        targets: dict[str, Any] = {}
        all_crops: list[dict[str, Any]] = []
        (x0, x1), (y0, y1), (z0, z1) = self.cfg.workspace_bounds_m

        for q in clean_queries:
            per_cam = detections.get(q) or {}
            head_dets = per_cam.get("cam_head") or []
            instances: list[dict[str, Any]] = []

            if head_dets:
                for idx, hdet in enumerate(head_dets[:4]):
                    u_h, v_h = hdet["center_uv"]
                    ray_h = self.kin.pixel_ray_world("cam_head", u_h, v_h, T_cams["cam_head"])
                    matched_rays = [ray_h]
                    matched_cams = ["cam_head"]
                    for wcam in ("cam_left_wrist", "cam_right_wrist"):
                        if wcam not in T_cams:
                            continue
                        best_ray = None
                        best_rms = 0.035  # strict 35 mm stereo ray residual
                        for wdet in per_cam.get(wcam) or []:
                            rw = self.kin.pixel_ray_world(wcam, wdet["center_uv"][0], wdet["center_uv"][1], T_cams[wcam])
                            p3, rms = self.kin.triangulate_rays([ray_h, rw])
                            if (
                                rms < best_rms
                                and x0 <= float(p3[0]) <= x1
                                and y0 <= float(p3[1]) <= y1
                                and (est_table_z_m - 0.03) <= float(p3[2]) <= z1
                            ):
                                best_rms = rms
                                best_ray = rw
                        if best_ray is not None:
                            matched_rays.append(best_ray)
                            matched_cams.append(wcam)

                    h_mask = unpack_mask_224(hdet["mask_packed"]) if "mask_packed" in hdet else None
                    color_name = _classify_color_name(cam_images["cam_head"], h_mask) if h_mask is not None else "unknown"
                    depth_est = None
                    if h_mask is not None and depth_m is not None and K_head_224 is not None and T_head_224 is not None:
                        depth_est = _backproject_mask_metric_depth(
                            h_mask, depth_m, K_head_224, T_head_224, est_table_z_m, cfg=self.cfg, arm_mask_head=arm_mask_head
                        )

                    # Priority 1: Multi-view stereo triangulation (0% monocular smoothing!)
                    if len(matched_rays) >= 2:
                        p_m, rms_m = self.kin.triangulate_rays(matched_rays)
                        p_m[2] = max(float(p_m[2]), est_table_z_m + 0.005)
                        method = "multi_view_stereo"
                        ext_mm = _estimate_plane_bbox_extents_mm(self.kin, "cam_head", hdet["bbox_xyxy"], T_cams["cam_head"], float(p_m[2]))
                        if depth_est is not None:
                            ext_mm[2] = round(max(15.0, float(depth_est["extent_mm"][2])), 1)
                        top_z_mm = round(max(float(p_m[2]) * 1000.0 + 12.0, float(depth_est["top_z_mm"]) if depth_est else 0.0), 1)
                        yaw_deg = float(depth_est["yaw_deg"]) if depth_est is not None else 0.0
                    else:
                        # Priority 2 vs Priority 3: Calibrated Table Plane Ray FIRST; Elevated Mono ONLY if off-table!
                        p_plane = self.kin.intersect_pixel_with_plane_z("cam_head", u_h, v_h, T_cams["cam_head"], plane_z_m=plane_z_m)
                        use_elevated_mono = False
                        if (
                            depth_est is not None
                            and bool(depth_calib.get("ok"))
                            and int(depth_est.get("n_depth_pts", 0)) >= 20
                            and float(depth_est["xyz_mm"][2]) <= est_tz_mm + 340.0
                        ):
                            if p_plane is None:
                                use_elevated_mono = True
                            elif float(depth_est["min_xyz_mm"][2]) >= est_tz_mm + 65.0 and float(depth_est["xyz_mm"][2]) >= est_tz_mm + 85.0:
                                use_elevated_mono = True
                            elif h_mask is not None:
                                ys_h = np.nonzero(h_mask > 0)[0]
                                if len(ys_h) > 0 and int(ys_h.max()) <= 78 and float(depth_est["min_xyz_mm"][2]) >= est_tz_mm + 95.0:
                                    use_elevated_mono = True

                        if use_elevated_mono and depth_est is not None:
                            p_m = np.asarray(depth_est["xyz_mm"], dtype=np.float64) / 1000.0
                            p_m[2] = max(float(p_m[2]), est_table_z_m + 0.015)
                            rms_m = 0.0
                            method = "calibrated_metric_depth_elevated"
                            ext_mm = list(depth_est["extent_mm"])
                            top_z_mm = round(max(float(depth_est["top_z_mm"]), float(p_m[2]) * 1000.0 + 10.0), 1)
                            yaw_deg = float(depth_est["yaw_deg"])
                        elif p_plane is not None:
                            p_m, rms_m = p_plane, 0.0
                            method = "calibrated_table_plane"
                            ext_mm = _estimate_plane_bbox_extents_mm(self.kin, "cam_head", hdet["bbox_xyxy"], T_cams["cam_head"], plane_z_m)
                            top_z_mm = round(float(p_m[2]) * 1000.0 + 16.0, 1)
                            yaw_deg = float(depth_est["yaw_deg"]) if depth_est is not None else 0.0
                        else:
                            continue

                    w_xyz_mm = [round(float(v) * 1000.0, 1) for v in p_m]
                    mid_z_mm = round(0.5 * (max(est_tz_mm, w_xyz_mm[2] - 0.5 * ext_mm[2]) + top_z_mm), 1)
                    top_center_xyz_mm = [w_xyz_mm[0], w_xyz_mm[1], top_z_mm]
                    instances.append(
                        {
                            "instance_id": len(instances),
                            "status": "ok",
                            "view_source": method,
                            "views": matched_cams,
                            "score": hdet["score"],
                            "color": color_name,
                            "ray_rms_mm": round(rms_m * 1000.0, 2),
                            "world_xyz_mm": w_xyz_mm,
                            "top_z_mm": top_z_mm,
                            "mid_height_z_mm": mid_z_mm,
                            "top_center_xyz_mm": top_center_xyz_mm,
                            "extent_mm": ext_mm,
                            "yaw_deg": round(yaw_deg, 1),
                            "head_bbox_xyxy": hdet["bbox_xyxy"],
                            "mask_pixels": int(hdet.get("mask_pixels", 0)),
                        }
                    )
                    # Attach 1.8x high-resolution crop for small/detailed targets or primary instance
                    bbox = hdet["bbox_xyxy"]
                    box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
                    is_small_detail = box_area < (110.0 * 110.0)
                    if len(all_crops) < int(max_zoom_crops) and (idx == 0 or is_small_detail):
                        all_crops.append(
                            {
                                "label": f"{q.replace(' ', '_')[:18]}_{idx}",
                                "camera": "cam_head",
                                "zoom": 1.8,
                                "image": render_zoom_crop_18x(cam_images["cam_head"], bbox, expand=1.8, out_size=(448, 448)),
                            }
                        )
            else:
                # Wrist-only calibrated plane fallback when occluded in cam_head
                for wcam in ("cam_left_wrist", "cam_right_wrist"):
                    if wcam not in T_cams:
                        continue
                    for wdet in (per_cam.get(wcam) or [])[:2]:
                        p_m = self.kin.intersect_pixel_with_plane_z(
                            wcam, wdet["center_uv"][0], wdet["center_uv"][1], T_cams[wcam], plane_z_m=plane_z_m
                        )
                        if p_m is None:
                            continue
                        w_xyz_mm = [round(float(v) * 1000.0, 1) for v in p_m]
                        ext_mm = _estimate_plane_bbox_extents_mm(self.kin, wcam, wdet["bbox_xyxy"], T_cams[wcam], plane_z_m)
                        w_mask = unpack_mask_224(wdet["mask_packed"]) if "mask_packed" in wdet else None
                        color_name = _classify_color_name(cam_images[wcam], w_mask) if w_mask is not None else "unknown"
                        instances.append(
                            {
                                "instance_id": len(instances),
                                "status": "ok",
                                "view_source": f"{wcam}_calibrated_plane",
                                "views": [wcam],
                                "score": wdet["score"],
                                "color": color_name,
                                "world_xyz_mm": w_xyz_mm,
                                "top_z_mm": round(w_xyz_mm[2] + 16.0, 1),
                                "mid_height_z_mm": w_xyz_mm[2],
                                "top_center_xyz_mm": [w_xyz_mm[0], w_xyz_mm[1], round(w_xyz_mm[2] + 16.0, 1)],
                                "extent_mm": ext_mm,
                                "yaw_deg": 0.0,
                            }
                        )
                        if len(all_crops) < int(max_zoom_crops):
                            all_crops.append(
                                {
                                    "label": f"{q.replace(' ', '_')[:16]}_{wcam}",
                                    "camera": wcam,
                                    "zoom": 1.8,
                                    "image": render_zoom_crop_18x(cam_images[wcam], wdet["bbox_xyxy"], expand=1.8, out_size=(448, 448)),
                                }
                            )

            targets[q] = {"count": len(instances), "instances": instances}

        return targets, all_crops[: int(max_zoom_crops)], depth_calib


__all__ = [
    "DojoGrounder",
    "render_zoom_crop_18x",
    "sanitize_phrase_dojo",
]
