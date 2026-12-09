"""Task agnostic Public Kinematic ext monitor: closes the 0.80..0.92 late-failure blind spot.

Upgrades core monitor while remaining 100% feature-compatible (identical 19D feature_vector() and
3D trigger_onehot_3()):
  - Extends triggerable horizon from 0.80 * step_limit -> 0.92 * step_limit.
  - Preserves all 3 core monitor rules across [earliest_step, 0.92 * step_limit].
  - Adds a targeted late-window (0.82..0.92) stationary unopen-gripper check catching episodes
    where both arms freeze with an un-released or idle closed gripper right before timeout.
  - Exposes is_late_fast_mode() when remaining_controls <= 90 so Fermata harness skips home reset
    and runs fast 1-2 action late correction + idle-arm hygiene.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from fermata.monitor.kinematic import GenericKinematicMonitorCore, principal_axis_sign_reversals


class GenericKinematicMonitorExt(GenericKinematicMonitorCore):
    """Public proprioception-only monitor extending trigger horizon to 0.92 * step_limit."""

    MAX_TRIGGER_RATIO_EXT: float = 0.92
    LATE_UNOPEN_START_RATIO: float = 0.82
    LATE_FAST_REMAINING_CONTROLS: int = 90

    def __init__(
        self,
        *,
        step_limit: int,
        earliest_step: int = 50,
        max_trigger_ratio: float = 0.92,
        stall_window: int = 35,
        osc_min_reversals: int = 3,
        osc_max_aperture_span: float = 0.08,
        osc_vel_deadband_mm: float = 0.5,
        late_unopen_window: int = 25,
        late_unopen_aperture_thresh: float = 0.85,
    ) -> None:
        super().__init__(
            step_limit=step_limit,
            earliest_step=earliest_step,
            stall_window=stall_window,
            osc_min_reversals=osc_min_reversals,
            osc_max_aperture_span=osc_max_aperture_span,
            osc_vel_deadband_mm=osc_vel_deadband_mm,
        )
        self.max_trigger_ratio = float(max_trigger_ratio)
        self.late_unopen_window = int(late_unopen_window)
        self.late_unopen_aperture_thresh = float(late_unopen_aperture_thresh)

    @property
    def max_trigger_step(self) -> int:
        return int(self.max_trigger_ratio * self.step_limit)

    @classmethod
    def is_late_fast_mode(cls, step: int, step_limit: int) -> bool:
        return (int(step_limit) - int(step)) <= cls.LATE_FAST_REMAINING_CONTROLS

    @staticmethod
    def trigger_onehot_3(reason: str | None) -> np.ndarray:
        """3D trigger-type encoding compatible with CalibratedModeRouter and ModeRouter."""
        r = str(reason or "")
        if r == "kinematic_quasi_static_stall":
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if r == "kinematic_oscillation_loop":
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if r in ("kinematic_repeated_regrasp", "late_stationary_closed_gripper"):
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)

    def update(
        self,
        qpos: np.ndarray,
        left_ee_xyz_m: np.ndarray,
        right_ee_xyz_m: np.ndarray,
        *,
        new_chunk: np.ndarray | None = None,
        global_step: int | None = None,
    ) -> dict[str, Any]:
        out = super().update(qpos, left_ee_xyz_m, right_ee_xyz_m, new_chunk=new_chunk)
        eff_step = int(self.step_count if global_step is None else global_step)
        ratio = float(eff_step / max(1, self.step_limit))

        # Enforce hard horizon cap (<= 0.92 * step_limit)
        if eff_step > self.max_trigger_step:
            return {"triggered": False, "reason": None, "features": out["features"], "late_fast_mode": False}

        reason = out["reason"]
        # Late-window stationary unopen/closed gripper detector (0.82..0.92 * budget)
        if reason is None and ratio >= self.LATE_UNOPEN_START_RATIO and len(self.qpos_hist) >= self.late_unopen_window:
            l_net25, _ = self._ee_stats(self.left_ee_hist, self.late_unopen_window)
            r_net25, _ = self._ee_stats(self.right_ee_hist, self.late_unopen_window)
            q_w25 = np.stack(list(self.qpos_hist)[-self.late_unopen_window :], axis=0)
            l_span25 = float(q_w25[:, 6].max() - q_w25[:, 6].min())
            r_span25 = float(q_w25[:, 13].max() - q_w25[:, 13].min())
            l_ap_now = float(q_w25[-1, 6])
            r_ap_now = float(q_w25[-1, 13])
            if (
                l_net25 < 5.0
                and r_net25 < 5.0
                and max(l_span25, r_span25) < 0.03
                and (l_ap_now < self.late_unopen_aperture_thresh or r_ap_now < self.late_unopen_aperture_thresh)
            ):
                reason = "late_stationary_closed_gripper"

        return {
            "triggered": reason is not None,
            "reason": reason,
            "features": out["features"],
            "late_fast_mode": self.is_late_fast_mode(eff_step, self.step_limit),
        }


__all__ = [
    "GenericKinematicMonitorExt",
    "principal_axis_sign_reversals",
]
