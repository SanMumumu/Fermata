"""Pure-RGB Multi-Source Geometrically Calibrated Metric Depth for Dual ARX-X5 (RoboDojo harness).

Ported from Fermata harness with the exact confidence-gated Hybrid Stereo-Plane + Monocular rules:
  1. Source 1: Dual ARX-X5 URDF+curobo collision-sphere FK front-surface anchors + Z-buffered arm mask.
  2. Source 2: Confidence-gated Head-Wrist Projective Plane-Sweep Stereo + SAM3 mask stereo correspondences:
     - Updates `est_table_z_m` ONLY when `n_stereo_inliers >= 4` AND `MAD <= 8.0 mm` (clamped strictly inside
       `[0.740, 0.790] m`); NEVER extrapolates tabletop height from mid-air FK slope!
     - Falls back smoothly to `cfg.nominal_table_z_m` (`0.765 m`) whenever stereo consensus is insufficient.
  3. Source 3: Calibrated tabletop plane anchors at `est_table_z_m` paired with FK + stereo anchors in
     deterministic RANSAC + Huber IRLS (`1/Z = a*d + b, a > 0`) to produce calibrated metric depth for
     elevated / tall / articulated targets.

Zero simulator privileged depth/GT, zero task name branching.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from fermata.harness.robodojo.embodiment import (
    ARX_X5_ROBODOJO,
    DualARXSphereFK,
    EmbodimentConfigDojo,
    extract_dojo_camera_matrices,
)

MAX_RAY_GAP_M = 0.032
INLIER_REL = 0.05
HUBER_REL = 0.02
MIN_ANCHORS = 3
MIN_STEREO_TABLE_INLIERS = 4
MAX_STEREO_TABLE_MAD_M = 0.008


def _camera(K: np.ndarray, T_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    K_m = np.asarray(K, dtype=np.float64).reshape(3, 3)
    E = np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
    return K_m, E[:, :3], E[:, 3]


def pixel_ray(pixel: tuple[float, float], K: np.ndarray, T_w2c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return `(origin_w, direction_w)` where `origin_w + z_cam * direction_w` is the 3D point at optical depth `z_cam`."""
    K_m, R, t = _camera(K, T_w2c)
    d_cam = np.array(
        [(float(pixel[1]) + 0.5 - K_m[0, 2]) / K_m[0, 0], (float(pixel[0]) + 0.5 - K_m[1, 2]) / K_m[1, 1], 1.0],
        dtype=np.float64,
    )
    return -R.T @ t, R.T @ d_cam


def project(xyz: np.ndarray, K: np.ndarray, T_w2c: np.ndarray) -> tuple[float, float, float]:
    """Project world point xyz -> `(row, col, depth_m)`."""
    K_m, R, t = _camera(K, T_w2c)
    p = R @ np.asarray(xyz, dtype=np.float64).reshape(3) + t
    if abs(p[2]) < 1e-9:
        return float("nan"), float("nan"), float(p[2])
    return (
        float(K_m[1, 1] * p[1] / p[2] + K_m[1, 2] - 0.5),
        float(K_m[0, 0] * p[0] / p[2] + K_m[0, 2] - 0.5),
        float(p[2]),
    )


def triangulate(
    pixel1: tuple[float, float],
    K1: np.ndarray,
    T1: np.ndarray,
    pixel2: tuple[float, float],
    K2: np.ndarray,
    T2: np.ndarray,
    *,
    max_gap_m: float = MAX_RAY_GAP_M,
) -> dict[str, Any]:
    """Triangulate `(row, col)` in view 1 and view 2 with strict ray-gap gate."""
    o1, d1 = pixel_ray(pixel1, K1, T1)
    o2, d2 = pixel_ray(pixel2, K2, T2)
    a, b, c = float(d1 @ d1), float(d1 @ d2), float(d2 @ d2)
    w = o1 - o2
    denom = a * c - b * b
    if denom < 1e-12 * a * c:
        return {"ok": False, "reason": "parallel_rays", "xyz": None, "gap_m": None}
    s = (b * float(d2 @ w) - c * float(d1 @ w)) / denom
    u = (a * float(d2 @ w) - b * float(d1 @ w)) / denom
    p1, p2 = o1 + s * d1, o2 + u * d2
    gap = float(np.linalg.norm(p1 - p2))
    xyz = 0.5 * (p1 + p2)
    if s <= 0.0 or u <= 0.0:
        return {"ok": False, "reason": "behind_camera", "xyz": xyz.tolist(), "gap_m": gap}
    if gap > max_gap_m:
        return {"ok": False, "reason": "gap_exceeded", "xyz": xyz.tolist(), "gap_m": gap}
    _, _, z1 = project(xyz, K1, T1)
    _, _, z2 = project(xyz, K2, T2)
    return {
        "ok": bool(z1 > 0.05 and z2 > 0.05),
        "reason": None,
        "xyz": xyz.tolist(),
        "gap_m": gap,
        "depth1_m": float(z1),
        "depth2_m": float(z2),
    }


def plane_anchors(
    pixels: list[tuple[int, int]],
    K: np.ndarray,
    T_w2c: np.ndarray,
    plane_z: float,
    *,
    max_depth_m: float = 3.0,
) -> list[tuple[int, int, float]]:
    out: list[tuple[int, int, float]] = []
    for row, col in pixels:
        origin, direction = pixel_ray((row, col), K, T_w2c)
        if abs(direction[2]) < 1e-9:
            continue
        z = (float(plane_z) - origin[2]) / direction[2]
        if 0.12 < z <= max_depth_m:
            out.append((int(row), int(col), float(z)))
    return out


def _solve_wls(d: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[float, float] | None:
    w = np.ones_like(d) if w is None else w
    sw = float(w.sum())
    sd = float((w * d).sum())
    sy = float((w * y).sum())
    sdd = float((w * d * d).sum())
    sdy = float((w * d * y).sum())
    det = sw * sdd - sd * sd
    if abs(det) < 1e-12 * max(1.0, sw * sdd):
        return None
    return (sw * sdy - sd * sy) / det, (sdd * sy - sd * sdy) / det


def fit_scale_shift(
    d: np.ndarray | list[float],
    z: np.ndarray | list[float],
    weights: np.ndarray | list[float] | None = None,
    *,
    trials: int = 350,
    inlier_rel: float = INLIER_REL,
    huber_rel: float = HUBER_REL,
    irls_iters: int = 10,
    seed: int = 0,
    min_anchors: int = MIN_ANCHORS,
) -> dict[str, Any]:
    """Fit `1/z = a*d + b` (`a > 0`) via deterministic RANSAC + Huber IRLS."""
    d_arr = np.asarray(d, dtype=np.float64).reshape(-1)
    z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
    w_arr = np.ones_like(d_arr) if weights is None else np.asarray(weights, dtype=np.float64).reshape(-1)
    keep = np.isfinite(d_arr) & np.isfinite(z_arr) & (z_arr > 0.05) & (z_arr < 5.0) & (w_arr > 0)
    index = np.nonzero(keep)[0]
    d_v, y_v, w_v = d_arr[keep], 1.0 / z_arr[keep], w_arr[keep]
    n = int(d_v.size)
    fail = {"ok": False, "a": None, "b": None, "inliers": [], "n": n, "median_rel_err": None}
    if n < min_anchors:
        return dict(fail, reason=f"insufficient_anchors:{n}")
    if float(np.ptp(d_v)) < 1e-4:
        return dict(fail, reason="degenerate_d_spread")

    if n * (n - 1) // 2 <= trials:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        rng = np.random.default_rng(seed)
        pairs = [tuple(int(x) for x in rng.choice(n, size=2, replace=False)) for _ in range(int(trials))]

    best: tuple[float, float] | None = None
    best_score = -1.0
    best_cnt = 0
    for i, j in pairs:
        dd = d_v[i] - d_v[j]
        if abs(dd) < 1e-4:
            continue
        a = (y_v[i] - y_v[j]) / dd
        if a <= 1e-6 or a > 50.0:
            continue
        b = y_v[i] - a * d_v[i]
        rel = np.abs(a * d_v + b - y_v) / y_v
        mask = rel <= inlier_rel
        cnt = int(mask.sum())
        if cnt < min_anchors:
            continue
        score = float(w_v[mask].sum()) - 0.1 * float(rel[mask].mean())
        if score > best_score:
            best = (float(a), float(b))
            best_score = score
            best_cnt = cnt

    if best is None or best_cnt < min_anchors:
        return dict(fail, reason="no_ransac_consensus")

    a, b = best
    inliers = (np.abs(a * d_v + b - y_v) / y_v) <= inlier_rel
    for _ in range(int(irls_iters)):
        r = np.abs(a * d_v[inliers] + b - y_v[inliers])
        delta = huber_rel * y_v[inliers]
        hw = w_v[inliers] * np.where(r <= delta, 1.0, delta / np.maximum(r, 1e-12))
        solved = _solve_wls(d_v[inliers], y_v[inliers], hw)
        if solved is None or solved[0] <= 1e-6:
            break
        na, nb = float(solved[0]), float(solved[1])
        again = (np.abs(na * d_v + nb - y_v) / y_v) <= inlier_rel
        if int(again.sum()) < min_anchors:
            break
        da = abs(na - a) / max(abs(a), 1e-9)
        db = abs(nb - b) / max(abs(b), 1e-9)
        a, b, inliers = na, nb, again
        if max(da, db) < 1e-6:
            break

    rel_final = np.abs(a * d_v[inliers] + b - y_v[inliers]) / y_v[inliers]
    return {
        "ok": True,
        "a": float(a),
        "b": float(b),
        "inliers": [int(i) for i in index[inliers]],
        "n": n,
        "median_rel_err": float(np.median(rel_final)),
        "reason": None,
    }


def apply_scale_shift(inverse_depth: np.ndarray, a: float, b: float, *, max_depth_m: float = 4.0) -> np.ndarray:
    inv = float(a) * np.asarray(inverse_depth, dtype=np.float64) + float(b)
    out = np.zeros(inv.shape, dtype=np.float64)
    ok = np.isfinite(inv) & (inv > 1.0 / float(max_depth_m))
    out[ok] = 1.0 / inv[ok]
    return out


def plane_sweep_table_z_dojo(
    images_224: dict[str, np.ndarray],
    cam_mats_224: dict[str, tuple[np.ndarray, np.ndarray]],
    qpos_14: np.ndarray,
    *,
    fk: DualARXSphereFK,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    object_mask_head: np.ndarray | None = None,
    extra_stereo_cands: list[tuple[int, int, float, float]] | None = None,
    z_step_m: float = 0.002,
    min_tile_ncc: float = 0.68,
) -> tuple[float, list[tuple[int, int]], dict[str, Any]]:
    """Confidence-gated Head-Wrist Projective Plane-Sweep Stereo tabletop estimator for RoboDojo."""
    prior_z = float(cfg.nominal_table_z_m)
    z_lo, z_hi = float(cfg.gated_table_z_range_m[0]), float(cfg.gated_table_z_range_m[1])
    if "cam_head" not in images_224 or "cam_head" not in cam_mats_224:
        return prior_z, [], {"ok": False, "reason": "no_cam_head", "est_table_z_m": prior_z, "n_matched_tiles": 0, "stereo_mad_mm": None}

    K_h, T_h = cam_mats_224["cam_head"]
    Kh, Rh, th = _camera(K_h, T_h)
    Kh_inv = np.linalg.inv(Kh)
    ch = -Rh.T @ th
    nh = Rh[:, 2]
    h, w = images_224["cam_head"].shape[:2]

    _, arm_h = fk.fk_anchors_and_arm_mask(qpos_14, K_h, T_h, img_shape=(h, w), mask_dilate_px=7)
    excl_h = arm_h > 0
    if object_mask_head is not None:
        k_obj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        excl_h = excl_h | (cv2.dilate((object_mask_head > 0).astype(np.uint8), k_obj) > 0)

    wrist_data = []
    for wc in ("cam_left_wrist", "cam_right_wrist"):
        if wc not in images_224 or wc not in cam_mats_224:
            continue
        Kw, Rw, tw = _camera(*cam_mats_224[wc])
        wh, ww = images_224[wc].shape[:2]
        _, arm_w = fk.fk_anchors_and_arm_mask(qpos_14, *cam_mats_224[wc], img_shape=(wh, ww), mask_dilate_px=7)
        valid_w = (arm_w == 0).astype(np.float32)
        valid_w[:6, :] = 0.0
        valid_w[-6:, :] = 0.0
        valid_w[:, :6] = 0.0
        valid_w[:, -6:] = 0.0
        R_rel = Rw @ Rh.T
        t_rel = tw - R_rel @ th
        wrist_data.append((Kw, R_rel, t_rel, images_224[wc].astype(np.float32), valid_w))

    if not wrist_data:
        return prior_z, [], {"ok": False, "reason": "no_wrist_views", "est_table_z_m": prior_z, "n_matched_tiles": 0, "stereo_mad_mm": None}

    img_h = images_224["cam_head"].astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    dc = np.stack(
        [(xx + 0.5 - Kh[0, 2]) / Kh[0, 0], (yy + 0.5 - Kh[1, 2]) / Kh[1, 1], np.ones_like(xx, dtype=np.float64)],
        axis=-1,
    )
    dw = dc @ Rh
    dw_z = np.where(np.abs(dw[..., 2]) > 1e-6, dw[..., 2], -1.0)
    (tx0, tx1), (ty0, ty1) = cfg.tabletop_xy_bounds_m

    zs = np.arange(z_lo, z_hi + 1e-4, float(z_step_m), dtype=np.float64)
    tile_best: dict[tuple[int, int, int], tuple[float, float, int, int]] = {}

    for zp in zs:
        denom = float(zp - ch[2])
        if abs(denom) < 0.05:
            continue
        t_ray = denom / dw_z
        pw_x = ch[0] + t_ray * dw[..., 0]
        pw_y = ch[1] + t_ray * dw[..., 1]
        in_tab = (
            (t_ray > 0.20)
            & (pw_x >= tx0 + 0.02)
            & (pw_x <= tx1 - 0.02)
            & (pw_y >= ty0 + 0.02)
            & (pw_y <= ty1 - 0.02)
            & (~excl_h)
        )

        for w_idx, (Kw, R_rel, t_rel, img_w, valid_w) in enumerate(wrist_data):
            H_h2w = Kw @ (R_rel + np.outer(t_rel, nh) / denom) @ Kh_inv
            warped_w = cv2.warpPerspective(img_w, H_h2w, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
            warped_m = cv2.warpPerspective(valid_w, H_h2w, (w, h), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_NEAREST) > 0.5
            ov = in_tab & warped_m
            if int(ov.sum()) < 72:
                continue
            for r0 in range(20, h - 14, 10):
                for c0 in range(14, w - 14, 10):
                    m_sub = ov[r0 : r0 + 14, c0 : c0 + 14]
                    if int(m_sub.sum()) < 48:
                        continue
                    p1 = img_h[r0 : r0 + 14, c0 : c0 + 14][m_sub]
                    p2 = warped_w[r0 : r0 + 14, c0 : c0 + 14][m_sub]
                    p1z = p1 - p1.mean(axis=0, keepdims=True)
                    p2z = p2 - p2.mean(axis=0, keepdims=True)
                    s1 = float(np.sqrt((p1z * p1z).sum()))
                    s2 = float(np.sqrt((p2z * p2z).sum()))
                    if s1 < 2.6 * np.sqrt(p1.size) or s2 < 2.6 * np.sqrt(p2.size):
                        continue
                    ncc = float((p1z * p2z).sum() / (s1 * s2))
                    if ncc >= float(min_tile_ncc):
                        key = (w_idx, r0, c0)
                        prev = tile_best.get(key)
                        if prev is None or ncc > prev[0]:
                            ys_t, xs_t = np.nonzero(m_sub)
                            tile_best[key] = (ncc, float(zp), int(r0 + np.median(ys_t)), int(c0 + np.median(xs_t)))

    raw_cands: list[tuple[int, int, int, float, float]] = [
        (w_idx, r_m, c_m, z_p, ncc_v) for (w_idx, _r0, _c0), (ncc_v, z_p, r_m, c_m) in tile_best.items()
    ]
    if extra_stereo_cands:
        for rr, cc, z_m, ncc_v in extra_stereo_cands:
            if (z_lo - 0.004) <= float(z_m) <= (z_hi + 0.004):
                raw_cands.append((2, int(rr), int(cc), float(z_m), float(ncc_v)))

    cell_best: dict[tuple[int, int, int], tuple[int, int, float, float]] = {}
    for b_idx, rr, cc, z_m, ncc_v in raw_cands:
        ck = (int(b_idx), int(rr) // 10, int(cc) // 10)
        prev = cell_best.get(ck)
        if prev is None or ncc_v > prev[3]:
            cell_best[ck] = (int(rr), int(cc), float(z_m), float(ncc_v))
    dedup = list(cell_best.values())

    if len(dedup) < MIN_STEREO_TABLE_INLIERS:
        return prior_z, [], {
            "ok": False,
            "reason": "insufficient_stereo_inliers",
            "est_table_z_m": prior_z,
            "n_matched_tiles": len(dedup),
            "n_raw_stereo_cands": len(raw_cands),
            "stereo_mad_mm": None,
        }

    cand_zs = np.array([c[2] for c in dedup], dtype=np.float64)
    best_band_mask = np.zeros(len(cand_zs), dtype=bool)
    best_band_cnt = -1
    for zc in zs:
        bm = np.abs(cand_zs - zc) <= 0.008
        cnt = int(bm.sum())
        if cnt > best_band_cnt:
            best_band_cnt = cnt
            best_band_mask = bm

    inl_zs = cand_zs[best_band_mask]
    n_inl = int(len(inl_zs))
    if n_inl < MIN_STEREO_TABLE_INLIERS:
        return prior_z, [], {
            "ok": False,
            "reason": "weak_stereo_consensus",
            "est_table_z_m": prior_z,
            "n_matched_tiles": n_inl,
            "n_raw_stereo_cands": len(raw_cands),
            "stereo_mad_mm": None,
        }

    z_med = float(np.median(inl_zs))
    mad_m = float(np.median(np.abs(inl_zs - z_med)))
    conf_ok = bool(n_inl >= MIN_STEREO_TABLE_INLIERS and mad_m <= MAX_STEREO_TABLE_MAD_M and n_inl >= max(4, int(0.60 * len(dedup))))
    if conf_ok:
        est_z = float(np.clip(z_med, z_lo, z_hi))
        inl_pts = [(dedup[i][0], dedup[i][1]) for i in np.nonzero(best_band_mask)[0]]
    else:
        est_z = prior_z
        inl_pts = []

    return est_z, inl_pts, {
        "ok": conf_ok,
        "reason": None if conf_ok else "mad_or_consensus_fail",
        "est_table_z_m": round(est_z, 5),
        "raw_stereo_med_z_m": round(z_med, 5),
        "n_matched_tiles": n_inl,
        "n_raw_stereo_cands": len(raw_cands),
        "stereo_mad_mm": round(mad_m * 1000.0, 2),
    }


def _sample_clean_table_pixels(
    K_head: np.ndarray,
    T_head: np.ndarray,
    est_table_z_m: float,
    arm_mask_head: np.ndarray,
    *,
    object_mask_head: np.ndarray | None = None,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    max_points: int = 28,
) -> list[tuple[int, int]]:
    h, w = arm_mask_head.shape[:2]
    Kh, _, _ = _camera(K_head, T_head)
    (tx0, tx1), (ty0, ty1) = cfg.tabletop_xy_bounds_m
    excl = arm_mask_head > 0
    if object_mask_head is not None:
        k_obj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        excl = excl | (cv2.dilate((object_mask_head > 0).astype(np.uint8), k_obj) > 0)

    pts: list[tuple[int, int]] = []
    for r in range(30, h - 10, 20):
        for c in range(16, w - 16, 26):
            if excl[r, c]:
                continue
            o, d = pixel_ray((float(r), float(c)), Kh, T_head)
            if d[2] >= -0.05:
                continue
            z = (est_table_z_m - o[2]) / d[2]
            if not (0.25 < z < 2.2):
                continue
            pw = o + z * d
            if (tx0 + 0.03) <= pw[0] <= (tx1 - 0.03) and (ty0 + 0.03) <= pw[1] <= (ty1 - 0.03):
                pts.append((int(r), int(c)))
    if len(pts) <= max_points:
        return pts
    idx = np.linspace(0, len(pts) - 1, max_points, dtype=int)
    return [pts[i] for i in idx]


def calibrate_metric_depth_dojo(
    inv_depth_head_224: np.ndarray | None,
    cam_images: dict[str, np.ndarray],
    qpos_14: np.ndarray,
    *,
    fk: DualARXSphereFK,
    ee_pose: dict[str, np.ndarray] | None = None,
    cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    stereo_mask_pairs: list[tuple[tuple[float, float], str, tuple[float, float]]] | None = None,
    object_mask_head: np.ndarray | None = None,
    enable_plane_sweep: bool = True,
) -> dict[str, Any]:
    """Full 3-source per-frame metric depth calibration for RoboDojo Dual ARX-X5."""
    h, w = (224, 224)
    cam_mats_224 = extract_dojo_camera_matrices(fk.kin, qpos_14, ee_pose=ee_pose, out_hw=(h, w))
    images_224 = {
        cname: (
            cv2.resize(np.asarray(cam_images[cname], dtype=np.uint8), (w, h), interpolation=cv2.INTER_AREA)
            if np.asarray(cam_images[cname]).shape[:2] != (h, w)
            else np.asarray(cam_images[cname], dtype=np.uint8)
        )
        for cname in ("cam_head", "cam_left_wrist", "cam_right_wrist")
        if cname in cam_images and cam_images[cname] is not None
    }
    K_head, T_head = cam_mats_224["cam_head"]

    # Source 1: Dual ARX-X5 FK front-surface anchors + Z-buffered arm self-occlusion mask
    fk_anchors_raw, arm_mask_head = fk.fk_anchors_and_arm_mask(
        qpos_14, K_head, T_head, img_shape=(h, w), mask_dilate_px=5
    )

    # Source 2B pre-pass: Multi-view SAM3 mask correspondences -> stereo anchors & tabletop candidates
    stereo_mask_anchors: list[tuple[int, int, float]] = []
    extra_table_cands: list[tuple[int, int, float, float]] = []
    (tx0, tx1), (ty0, ty1) = cfg.tabletop_xy_bounds_m
    z_lo, z_hi = float(cfg.gated_table_z_range_m[0]), float(cfg.gated_table_z_range_m[1])
    if stereo_mask_pairs:
        for (r1, c1), wrist_cam, (r2, c2) in stereo_mask_pairs:
            if wrist_cam not in cam_mats_224:
                continue
            K_w, T_w = cam_mats_224[wrist_cam]
            tri = triangulate((r1, c1), K_head, T_head, (r2, c2), K_w, T_w, max_gap_m=MAX_RAY_GAP_M)
            if tri["ok"] and 0.25 <= float(tri["depth1_m"]) <= 1.85:
                ri, ci = int(np.clip(round(r1), 0, h - 1)), int(np.clip(round(c1), 0, w - 1))
                stereo_mask_anchors.append((ri, ci, float(tri["depth1_m"])))
                pw = np.asarray(tri["xyz"], dtype=np.float64)
                if (
                    (tx0 + 0.02) <= pw[0] <= (tx1 - 0.02)
                    and (ty0 + 0.02) <= pw[1] <= (ty1 - 0.02)
                    and (z_lo - 0.004) <= pw[2] <= (z_hi + 0.004)
                ):
                    extra_table_cands.append((ri, ci, float(pw[2]), 0.90))

    # Source 2A: Confidence-gated Head-Wrist Plane-Sweep Stereo tabletop estimator
    ps_diag: dict[str, Any] = {"ok": False, "n_matched_tiles": 0, "stereo_mad_mm": None}
    ps_tiles: list[tuple[int, int]] = []
    est_table_z_m = float(cfg.nominal_table_z_m)
    if enable_plane_sweep:
        est_table_z_m, ps_tiles, ps_diag = plane_sweep_table_z_dojo(
            images_224,
            cam_mats_224,
            qpos_14,
            fk=fk,
            cfg=cfg,
            object_mask_head=object_mask_head,
            extra_stereo_cands=extra_table_cands,
        )

    if inv_depth_head_224 is None:
        return {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(est_table_z_m),
            "arm_mask_head": arm_mask_head,
            "cam_mats_224": cam_mats_224,
            "n_fk_anchors": len(fk_anchors_raw),
            "n_stereo_mask_anchors": len(stereo_mask_anchors),
            "n_stereo_epipolar_anchors": int(ps_diag.get("n_matched_tiles", 0)),
            "plane_sweep_diag": ps_diag,
            "reason": "no_inv_depth",
        }

    inv_d = np.asarray(inv_depth_head_224, dtype=np.float64)
    if inv_d.shape != (h, w):
        inv_d = cv2.resize(inv_d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64)

    # Filter FK anchors away from depth discontinuity edges
    d_gx = cv2.Sobel(inv_d.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    d_gy = cv2.Sobel(inv_d.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    d_grad = np.hypot(d_gx, d_gy)
    d_grad_thresh = float(np.percentile(d_grad, 90)) + 0.05

    anchors_d: list[float] = []
    anchors_z: list[float] = []
    anchors_w: list[float] = []
    n_fk = 0
    for r_i, c_i, z_m, _link in fk_anchors_raw:
        if d_grad[r_i, c_i] > d_grad_thresh:
            continue
        patch3 = inv_d[max(0, r_i - 1) : min(h, r_i + 2), max(0, c_i - 1) : min(w, c_i + 2)]
        anchors_d.append(float(np.percentile(patch3, 75)))
        anchors_z.append(float(z_m))
        anchors_w.append(1.5)
        n_fk += 1
    if n_fk < 4 and len(fk_anchors_raw) > n_fk:
        for r_i, c_i, z_m, _link in fk_anchors_raw:
            patch3 = inv_d[max(0, r_i - 1) : min(h, r_i + 2), max(0, c_i - 1) : min(w, c_i + 2)]
            anchors_d.append(float(np.percentile(patch3, 75)))
            anchors_z.append(float(z_m))
            anchors_w.append(1.0)
            n_fk += 1

    n_stereo_mask = 0
    for ri, ci, dm in stereo_mask_anchors:
        anchors_d.append(float(inv_d[ri, ci]))
        anchors_z.append(float(dm))
        anchors_w.append(2.0)
        n_stereo_mask += 1

    table_pixels = _sample_clean_table_pixels(
        K_head, T_head, est_table_z_m, arm_mask_head, object_mask_head=object_mask_head, cfg=cfg, max_points=28
    )
    seen_tp = set(table_pixels)
    for pt in ps_tiles[:16]:
        if pt not in seen_tp:
            table_pixels.append(pt)
            seen_tp.add(pt)

    n_table_anchors = 0
    t_anch = plane_anchors(table_pixels, K_head, T_head, est_table_z_m)
    for ri, ci, zm in t_anch:
        if 1 <= ri < h - 1 and 1 <= ci < w - 1:
            anchors_d.append(float(np.median(inv_d[ri - 1 : ri + 2, ci - 1 : ci + 2])))
            anchors_z.append(float(zm))
            anchors_w.append(1.1 if ps_diag["ok"] else 0.9)
            n_table_anchors += 1

    fit_final = fit_scale_shift(anchors_d, anchors_z, anchors_w, inlier_rel=INLIER_REL, huber_rel=HUBER_REL)
    if not fit_final["ok"]:
        fit_final = fit_scale_shift(anchors_d, anchors_z, anchors_w, inlier_rel=0.09, huber_rel=0.03)

    if not fit_final["ok"]:
        return {
            "ok": False,
            "depth_m": None,
            "est_table_z_m": float(est_table_z_m),
            "arm_mask_head": arm_mask_head,
            "cam_mats_224": cam_mats_224,
            "a": None,
            "b": None,
            "n_fk_anchors": n_fk,
            "n_stereo_mask_anchors": n_stereo_mask,
            "n_stereo_epipolar_anchors": int(ps_diag.get("n_matched_tiles", 0)),
            "n_table_anchors": n_table_anchors,
            "plane_sweep_diag": ps_diag,
        }

    depth_final = apply_scale_shift(inv_d, fit_final["a"], fit_final["b"], max_depth_m=4.0)
    return {
        "ok": True,
        "depth_m": depth_final,
        "est_table_z_m": float(est_table_z_m),
        "arm_mask_head": arm_mask_head,
        "cam_mats_224": cam_mats_224,
        "a": float(fit_final["a"]),
        "b": float(fit_final["b"]),
        "median_rel_err": float(fit_final["median_rel_err"]),
        "n_inliers": len(fit_final["inliers"]),
        "n_total_anchors": int(fit_final["n"]),
        "n_fk_anchors": n_fk,
        "n_stereo_mask_anchors": n_stereo_mask,
        "n_stereo_epipolar_anchors": int(ps_diag.get("n_matched_tiles", 0)),
        "n_table_anchors": n_table_anchors,
        "plane_sweep_diag": ps_diag,
    }


__all__ = [
    "apply_scale_shift",
    "calibrate_metric_depth_dojo",
    "fit_scale_shift",
    "pixel_ray",
    "plane_anchors",
    "plane_sweep_table_z_dojo",
    "project",
    "triangulate",
]
