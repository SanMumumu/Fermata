"""ARX-X5 Embodiment Config & Dual-Arm URDFSphereFK for RoboDojo (RoboDojo harness).

Strictly public-observation compliant (0 simulator GT, 0 task name branching):
- Loads RoboDojo's public `Assets/Robots/x5/X5A.urdf` + `curobo.yml` collision spheres + `robot_config.yml`.
- Wraps `DualARXKinematics` (with `policy_planner_wrist.json` & `x5_link_hulls.json`) and dynamically
  tracks calibrated physical arm bases (`calibrate_bases_from_obs`) so FK pixel projection error < 1.0 px.
- Produces Z-buffered dual-arm occlusion masks & thick-link front-surface 3D depth anchors on ANY camera
  resolution (640x480, 448x448, or 224x224) for both metric depth calibration and external motion masking.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from fermata.paths import robodojo_root

from fermata.harness.robodojo.arx_kinematics import (
    CAMERAS,
    DualARXKinematics,
    PIXEL_CENTER,
)

ROBODOJO_ROOT = robodojo_root()
X5_ROBOT_DIR = ROBODOJO_ROOT / "Assets/Robots/x5"
X5_URDF_PATH = X5_ROBOT_DIR / "X5A.urdf"
X5_CUROBO_YML = X5_ROBOT_DIR / "curobo.yml"

# Calibrated from RoboDojo ARX-X5 real Isaac Sim 5.1 measurements (empty=0.000, 45mm block=0.252 -> ~0.0056/mm;
# thin objects 3-14mm like coins/tiles/cards/keys/tubes/cloth yield holding aperture 0.018-0.080).
OCCUPIED_APERTURE_MIN_ARX = 0.015
OCCUPIED_APERTURE_MAX_ARX = 0.880
EMPTY_GRASP_APERTURE_THRESH_ARX = 0.012
IDLE_OPEN_TARGET_THRESH_ARX = 0.920


@dataclass(frozen=True)
class EmbodimentConfigDojo:
    """Hardware-only embodiment parameters for Dual ARX-X5 on RoboDojo (zero task specific logic)."""

    name: str
    urdf_path: str
    curobo_yml_path: str
    tcp_offset_m: float
    fingertip_extra_m: float
    gripper_scale: tuple[float, float]
    nominal_table_z_m: float
    gated_table_z_range_m: tuple[float, float]
    table_z_range_m: tuple[float, float]
    tabletop_xy_bounds_m: tuple[tuple[float, float], tuple[float, float]]
    workspace_bounds_m: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]


ARX_X5_ROBODOJO = EmbodimentConfigDojo(
    name="arx_x5_robodojo",
    urdf_path=str(X5_URDF_PATH),
    curobo_yml_path=str(X5_CUROBO_YML),
    tcp_offset_m=0.145,
    fingertip_extra_m=0.0126,
    gripper_scale=(-0.01, 0.044),
    nominal_table_z_m=0.765,
    gated_table_z_range_m=(0.740, 0.790),
    table_z_range_m=(0.720, 0.810),
    tabletop_xy_bounds_m=((-0.55, 0.55), (-0.42, 0.32)),
    workspace_bounds_m=((-0.65, 0.65), (-0.55, 0.45), (0.70, 1.40)),
)


def scale_intrinsic_hw(
    K_native: np.ndarray,
    native_hw: tuple[int, int],
    out_hw: tuple[int, int],
) -> np.ndarray:
    """Scale native pinhole K (640x480) cleanly to target (out_h, out_w) preserving PIXEL_CENTER convention."""
    nh, nw = int(native_hw[0]), int(native_hw[1])
    oh, ow = int(out_hw[0]), int(out_hw[1])
    K = np.asarray(K_native, dtype=np.float64).reshape(3, 3).copy()
    sx = float(ow) / max(1.0, float(nw))
    sy = float(oh) / max(1.0, float(nh))
    K[0, 0] *= sx
    K[0, 2] = (K[0, 2] - PIXEL_CENTER) * sx + PIXEL_CENTER
    K[1, 1] *= sy
    K[1, 2] = (K[1, 2] - PIXEL_CENTER) * sy + PIXEL_CENTER
    return K


def extract_dojo_camera_matrices(
    kin: DualARXKinematics,
    qpos_14: np.ndarray,
    *,
    ee_pose: dict[str, np.ndarray] | None = None,
    out_hw: tuple[int, int] = (224, 224),
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compute (K_out, T_w2c_3x4) for all 3 RoboDojo public cameras at resolution `out_hw`."""
    mats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cname in CAMERAS:
        intr = kin.intrinsics[cname]
        K_out = scale_intrinsic_hw(intr.K, (intr.height, intr.width), out_hw)
        T_w_opt = kin.camera_T_world_opt(cname, qpos14=qpos_14, ee_pose=ee_pose)
        T_opt_w = np.linalg.inv(T_w_opt)
        mats[cname] = (K_out, T_opt_w[:3, :4].astype(np.float64))
    return mats


class DualARXSphereFK:
    """Pure-NumPy Dual ARX-X5 URDF + Collision Sphere Projector for RoboDojo.

    Combines `DualARXKinematics` (calibrated physical arm bases) with the 65 public collision spheres
    from `Assets/Robots/x5/curobo.yml` plus dynamic gripper-jaw spheres (`link7`, `link8`).
    """

    # Links whose front-surface spheres are reliable FK anchors (large radius, clear visibility in cam_head)
    ANCHOR_LINKS = frozenset({"link2", "link3", "link4", "link5", "link6", "camera_base"})

    def __init__(
        self,
        kin: DualARXKinematics | None = None,
        cfg: EmbodimentConfigDojo = ARX_X5_ROBODOJO,
    ) -> None:
        self.cfg = cfg
        self.kin = kin if kin is not None else DualARXKinematics(ROBODOJO_ROOT)
        self.link_spheres: dict[str, list[tuple[np.ndarray, float]]] = {}
        self._load_curobo_spheres(Path(cfg.curobo_yml_path))

    def _load_curobo_spheres(self, yml_path: Path) -> None:
        data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
        rcfg = data.get("robot_cfg", data)
        kin_sec = rcfg.get("kinematics", rcfg) if isinstance(rcfg, dict) else {}
        col = kin_sec.get("collision_spheres") or {}
        for link_name, slist in col.items():
            if not isinstance(slist, list):
                continue
            entries: list[tuple[np.ndarray, float]] = []
            for item in slist:
                c = np.asarray(item["center"], dtype=np.float64).reshape(3)
                r = float(item["radius"])
                if r > 1e-4:
                    entries.append((c, r))
            if entries:
                self.link_spheres[str(link_name)] = entries

    def _gripper_jaw_spheres_world(self, T_w_l6: np.ndarray, grip_norm: float) -> list[tuple[np.ndarray, float, str]]:
        """Approximate ARX-X5 parallel gripper finger tips in link6 frame for complete arm masking."""
        low, high = self.cfg.gripper_scale
        jaw_y = float(np.clip(low + float(np.clip(grip_norm, 0.0, 1.0)) * (high - low), 0.0, 0.05))
        R6, t6 = T_w_l6[:3, :3], T_w_l6[:3, 3]
        out: list[tuple[np.ndarray, float, str]] = []
        for sign, lname in ((1.0, "link7"), (-1.0, "link8")):
            for x_off in (0.105, 0.135, 0.155):
                p_loc = np.array([x_off, sign * (jaw_y + 0.008), 0.0], dtype=np.float64)
                out.append((R6 @ p_loc + t6, 0.016, lname))
        return out

    def all_world_spheres(self, qpos_14: np.ndarray) -> list[tuple[np.ndarray, float, str, str]]:
        """Return [(center_w_m, radius_m, arm, link_name)] for both ARX-X5 arms."""
        q = np.asarray(qpos_14, dtype=np.float64).reshape(14)
        spheres: list[tuple[np.ndarray, float, str, str]] = []
        for arm, sl_arm, g_idx in (("left", slice(0, 6), 6), ("right", slice(7, 13), 13)):
            poses = self.kin.all_link_poses_world(arm, q[sl_arm])
            for lname, slist in self.link_spheres.items():
                T_l = poses.get(lname)
                if T_l is None:
                    continue
                R_l, t_l = T_l[:3, :3], T_l[:3, 3]
                for c_loc, rad in slist:
                    spheres.append((R_l @ c_loc + t_l, float(rad), arm, lname))
            T_l6 = poses.get("link6")
            if T_l6 is not None:
                for cw, rad, lname in self._gripper_jaw_spheres_world(T_l6, float(q[g_idx])):
                    spheres.append((cw, rad, arm, lname))
        return spheres

    def fk_anchors_and_arm_mask(
        self,
        qpos_14: np.ndarray,
        K: np.ndarray,
        T_w2c: np.ndarray,
        *,
        img_shape: tuple[int, int] = (224, 224),
        mask_dilate_px: int = 5,
        min_radius_for_anchor_m: float = 0.022,
    ) -> tuple[list[tuple[int, int, float, str]], np.ndarray]:
        """Project both ARX-X5 arms into camera `(K, T_w2c)` -> `(fk_anchors, arm_mask_uint8)`.

        `fk_anchors`: list of `(row, col, front_surface_depth_m, arm_link_tag)` strictly Z-buffered so
        occluded far spheres behind closer links are discarded.
        `arm_mask_uint8`: binary mask (0 or 255) of all projected robot arm + gripper + wrist-cam silhouettes.
        """
        h, w = int(img_shape[0]), int(img_shape[1])
        K_m = np.asarray(K, dtype=np.float64).reshape(3, 3)
        E = np.asarray(T_w2c, dtype=np.float64).reshape(-1, 4)[:3]
        R, t = E[:, :3], E[:, 3]
        fx, fy, cx, cy = float(K_m[0, 0]), float(K_m[1, 1]), float(K_m[0, 2]), float(K_m[1, 2])

        arm_mask = np.zeros((h, w), dtype=np.uint8)
        z_buf = np.full((h, w), np.inf, dtype=np.float32)

        spheres = self.all_world_spheres(qpos_14)
        projected: list[tuple[int, int, float, float, str, str]] = []

        for cw, rad, arm, lname in spheres:
            pc = R @ cw + t
            zc = float(pc[2])
            if zc <= 0.08 or zc > 3.0:
                continue
            u = fx * float(pc[0]) / zc + cx - PIXEL_CENTER
            v = fy * float(pc[1]) / zc + cy - PIXEL_CENTER
            r_px = max(2, int(round(0.5 * (fx + fy) * rad / zc)))
            ui, vi = int(round(u)), int(round(v))
            if ui + r_px < 0 or ui - r_px >= w or vi + r_px < 0 or vi - r_px >= h:
                continue
            # Rasterize filled sphere circle into arm_mask and update Z-buffer with front-surface depth
            z_front = max(0.05, zc - rad)
            cv2.circle(arm_mask, (ui, vi), r_px, 255, thickness=-1)
            y0, y1 = max(0, vi - r_px), min(h, vi + r_px + 1)
            x0, x1 = max(0, ui - r_px), min(w, ui + r_px + 1)
            if y1 > y0 and x1 > x0:
                yy, xx = np.ogrid[y0:y1, x0:x1]
                inside = (yy - vi) ** 2 + (xx - ui) ** 2 <= r_px * r_px
                sub_z = z_buf[y0:y1, x0:x1]
                sub_z[inside] = np.minimum(sub_z[inside], np.float32(z_front))
            if (
                lname in self.ANCHOR_LINKS
                and rad >= min_radius_for_anchor_m
                and 3 <= vi < h - 3
                and 3 <= ui < w - 3
            ):
                projected.append((vi, ui, float(z_front), float(rad), arm, lname))

        # Keep only unoccluded front-surface FK anchors (matching Z-buffer within 1.5 cm)
        anchors: list[tuple[int, int, float, str]] = []
        seen_cells: set[tuple[int, int]] = set()
        projected.sort(key=lambda item: item[2])
        for vi, ui, z_front, _rad, arm, lname in projected:
            if z_front <= float(z_buf[vi, ui]) + 0.015:
                cell = (vi // 6, ui // 6)
                if cell not in seen_cells:
                    seen_cells.add(cell)
                    anchors.append((vi, ui, z_front, f"{arm}_{lname}"))

        if mask_dilate_px > 0 and np.any(arm_mask > 0):
            k = 2 * int(mask_dilate_px) + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            arm_mask = cv2.dilate(arm_mask, kernel)

        return anchors, arm_mask

    def verify_fk_projection_px(
        self,
        raw_obs: dict[str, Any],
        qpos_14: np.ndarray,
    ) -> dict[str, Any]:
        """Verify FK link6 projection in cam_head matches observed public ee_pose (< 1.0 px error)."""
        q = np.asarray(qpos_14, dtype=np.float64).reshape(14)
        st = raw_obs.get("state") or {}
        T_head = self.kin.camera_T_world_opt("cam_head", qpos14=q)
        errs_mm: dict[str, float] = {}
        errs_px: dict[str, float] = {}
        for arm, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
            ep = st.get(f"{arm}_ee_pose")
            if ep is None or len(ep) < 3:
                continue
            obs_xyz = np.asarray(ep[:3], dtype=np.float64)
            fk_xyz = self.kin.forward_link6_world(arm, q[sl])[:3, 3]
            errs_mm[arm] = round(float(np.linalg.norm(fk_xyz - obs_xyz) * 1000.0), 4)
            u1, v1, _ = self.kin.project_world_to_pixel("cam_head", obs_xyz, T_head)
            u2, v2, _ = self.kin.project_world_to_pixel("cam_head", fk_xyz, T_head)
            errs_px[arm] = round(float(np.hypot(u1 - u2, v1 - v2)), 4)
        max_px = max(errs_px.values()) if errs_px else 0.0
        max_mm = max(errs_mm.values()) if errs_mm else 0.0
        return {
            "ok": bool(max_px < 1.0 and max_mm < 1.0),
            "max_err_px": max_px,
            "max_err_mm": max_mm,
            "per_arm_err_px": errs_px,
            "per_arm_err_mm": errs_mm,
        }


__all__ = [
    "ARX_X5_ROBODOJO",
    "DualARXSphereFK",
    "EMPTY_GRASP_APERTURE_THRESH_ARX",
    "EmbodimentConfigDojo",
    "IDLE_OPEN_TARGET_THRESH_ARX",
    "OCCUPIED_APERTURE_MAX_ARX",
    "OCCUPIED_APERTURE_MIN_ARX",
    "ROBODOJO_ROOT",
    "extract_dojo_camera_matrices",
    "scale_intrinsic_hw",
]
