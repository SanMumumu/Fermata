"""Motion-Aware Stall Monitor (`MonitorDojo`) for RoboDojo harness — Zero Task Name Branching.

Eliminates waiting false-positive triggers (11/14 harms in the earlier Plan B baseline on dynamic conveyor/demonstration scenes):
- Wraps canonical `UniversalKinematicMonitor` (19D kinematic features + 3D trigger reason).
- Whenever a `cam_head` RGB frame is available, projects the dual ARX-X5 `DualARXSphereFK` arm silhouette mask
  and computes pixel motion strictly OUTSIDE the robot arms (`external_scene_motion`):
    * `ext_motion_mean`: mean abs grayscale diff outside robot arm mask (0..255, normalized /25.0)
    * `ext_motion_p95`: 95th-percentile abs diff outside robot arm mask (0..255, normalized /40.0)
    * `ext_moving_area_frac`: fraction of non-arm workspace pixels with abs diff >= 12 gray levels
- When the robot arms are intentionally hovering (`raw_reason == 'kinematic_quasi_static_stall'`) while
  external scene motion is active (`ext_moving_area_frac >= 0.012` OR `ext_motion_p95 >= 14.0` gray levels),
  automatically suppresses the false-positive stall trigger AND exports the 3D `ext_motion_3` vector to
  `ModeRouterDojo` and `[ENTRY CONTEXT]`!
"""

from __future__ import annotations

from collections import deque
import importlib.util
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from fermata.core.monitor import UniversalKinematicMonitor, encode_trigger_reason_3d
from fermata.harness.robodojo.embodiment import (
    DualARXSphereFK,
    extract_dojo_camera_matrices,
)


# Purely physical pixel-change thresholds (0 task names!)
EXT_MOTION_PIXEL_DIFF_THRESH = 12.0  # gray levels out of 255 (well above RTX DLAA/GI jitter ~2-4)
EXT_MOTION_SUPPRESS_AREA_FRAC = 0.012  # >= 1.2% of non-arm workspace pixels actively moving
EXT_MOTION_SUPPRESS_P95 = 14.0  # OR P95 non-arm diff >= 14 gray levels
EXT_MOTION_SUPPRESS_WINDOW = 2  # recent RGB observations window


class MonitorDojo:
    """Kinematic + URDFSphereFK-Masked External Scene Motion Monitor (0 task name branching)."""

    def __init__(
        self,
        embodiment: Any,
        fk: DualARXSphereFK,
        *,
        step_limit: int,
        hyperparams: dict[str, Any] | None = None,
        suppress_area_frac: float = EXT_MOTION_SUPPRESS_AREA_FRAC,
        suppress_p95: float = EXT_MOTION_SUPPRESS_P95,
    ) -> None:
        self.base_mon = UniversalKinematicMonitor(embodiment, step_limit=step_limit, hyperparams=hyperparams)
        self.fk = fk
        self.kin = fk.kin
        self.suppress_area_frac = float(suppress_area_frac)
        self.suppress_p95 = float(suppress_p95)
        self._prev_gray_small: np.ndarray | None = None
        self._prev_arm_mask: np.ndarray | None = None
        self._prev_rgb_step: int = -999
        self._motion_hist: deque[tuple[float, float, float]] = deque(maxlen=6)
        self.latest_motion: dict[str, float] = {
            "ext_motion_mean_raw": 0.0,
            "ext_motion_p95_raw": 0.0,
            "ext_moving_area_frac": 0.0,
            "ext_motion_active": 0.0,
        }
        self.suppressed_stall_count: int = 0

    def observe_rgb(
        self,
        cam_head_rgb: np.ndarray,
        qpos_14: np.ndarray,
        *,
        step_idx: int,
        ee_pose: dict[str, np.ndarray] | None = None,
    ) -> dict[str, float]:
        """Update external scene motion from `cam_head` RGB outside the projected dual ARX-X5 arm silhouette."""
        hw = (120, 160)
        small_rgb = cv2.resize(np.asarray(cam_head_rgb, dtype=np.uint8), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        mats = extract_dojo_camera_matrices(self.kin, qpos_14, ee_pose=ee_pose, out_hw=hw)
        K_h, T_h = mats["cam_head"]
        _, arm_mask = self.fk.fk_anchors_and_arm_mask(qpos_14, K_h, T_h, img_shape=hw, mask_dilate_px=7)

        if self._prev_gray_small is not None and self._prev_arm_mask is not None and int(step_idx) > self._prev_rgb_step:
            # Exclude pixels occupied by either previous or current robot arm silhouette (and top 12% background ceiling)
            valid = (arm_mask == 0) & (self._prev_arm_mask == 0)
            valid[:14, :] = False
            n_valid = int(valid.sum())
            if n_valid >= 200:
                diff = np.abs(gray - self._prev_gray_small)
                d_val = diff[valid]
                mean_d = float(np.mean(d_val))
                p95_d = float(np.percentile(d_val, 95))
                area_f = float(np.mean(d_val >= EXT_MOTION_PIXEL_DIFF_THRESH))
                self._motion_hist.append((mean_d, p95_d, area_f))
                # Use max over the last 2 RGB checks to avoid missing pulsed conveyor/support-arm steps
                recent = list(self._motion_hist)[-EXT_MOTION_SUPPRESS_WINDOW:]
                max_p95 = max(x[1] for x in recent)
                max_area = max(x[2] for x in recent)
                active = bool((max_area >= self.suppress_area_frac) or (max_p95 >= self.suppress_p95))
                self.latest_motion = {
                    "ext_motion_mean_raw": round(mean_d, 3),
                    "ext_motion_p95_raw": round(p95_d, 3),
                    "ext_moving_area_frac": round(area_f, 4),
                    "ext_motion_active": 1.0 if active else 0.0,
                }

        self._prev_gray_small = gray
        self._prev_arm_mask = arm_mask
        self._prev_rgb_step = int(step_idx)
        return dict(self.latest_motion)

    def ext_motion_vector_3d(self) -> np.ndarray:
        """Normalized 3D external scene motion vector for ModeRouterDojo."""
        return np.asarray(
            [
                float(self.latest_motion["ext_motion_mean_raw"]) / 25.0,
                float(self.latest_motion["ext_motion_p95_raw"]) / 40.0,
                float(self.latest_motion["ext_moving_area_frac"]) * 10.0,
            ],
            dtype=np.float32,
        )

    def update(
        self,
        qpos_14: np.ndarray,
        *,
        new_chunk: np.ndarray | None = None,
        cam_head_rgb: np.ndarray | None = None,
        step_idx: int | None = None,
        ee_pose: dict[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Update kinematic monitor + optional external scene motion and apply waiting-suppression guard."""
        q = np.asarray(qpos_14, dtype=np.float32).reshape(14)
        cur_step = int(self.base_mon.step_count if step_idx is None else step_idx)
        if cam_head_rgb is not None:
            self.observe_rgb(cam_head_rgb, q, step_idx=cur_step, ee_pose=ee_pose)

        l_xyz, _ = self.kin.tcp_pose_world("left", q[:6])
        r_xyz, _ = self.kin.tcp_pose_world("right", q[7:13])
        res = self.base_mon.update(
            q,
            {"left": l_xyz, "right": r_xyz},
            {"left": float(np.clip(q[6], 0.0, 1.0)), "right": float(np.clip(q[13], 0.0, 1.0))},
            new_chunk=new_chunk,
        )

        # Waiting FP suppression: when arms are quasi-static ONLY because external scene is actively moving
        suppressed = False
        if res["triggered"] and res["reason"] == "kinematic_quasi_static_stall":
            if float(self.latest_motion.get("ext_motion_active", 0.0)) > 0.5:
                suppressed = True
                self.suppressed_stall_count += 1
                # Rewind cooldown latch so a real stall after external motion stops can still trigger immediately
                self.base_mon.last_trigger_step = -9999
                res["triggered"] = False
                res["reason"] = None

        res["suppressed_by_external_motion"] = suppressed
        res["external_scene_motion"] = dict(self.latest_motion)
        res["ext_motion_3"] = self.ext_motion_vector_3d()
        return res

    def feature_vector(self) -> np.ndarray:
        return np.asarray(self.base_mon.feature_vector(), dtype=np.float32).reshape(19)


__all__ = [
    "EXT_MOTION_PIXEL_DIFF_THRESH",
    "EXT_MOTION_SUPPRESS_AREA_FRAC",
    "EXT_MOTION_SUPPRESS_P95",
    "MonitorDojo",
    "encode_trigger_reason_3d",
]
