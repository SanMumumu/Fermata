"""Task agnostic public kinematic core monitor eliminating normal reach-retract false positives."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


def principal_axis_sign_reversals(
    hist: deque[np.ndarray],
    win: int = 50,
    deadband_mm: float = 0.5,
) -> int:
    """Count sign reversals of EE velocity along the trajectory's principal 3D motion axis.

    A normal single reach-and-retract has 1 reversal; genuine oscillatory loops exhibit >= 3 reversals.
    """
    if len(hist) < 4:
        return 0
    arr = np.stack(list(hist)[-win:], axis=0).astype(np.float64) * 1000.0
    centered = arr - arr.mean(axis=0, keepdims=True)
    if float(np.linalg.norm(centered)) < 1e-3:
        return 0
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    vel_proj = np.diff(arr, axis=0) @ axis
    active = vel_proj[np.abs(vel_proj) >= deadband_mm]
    if len(active) < 2:
        return 0
    signs = np.sign(active)
    return int(np.sum(signs[1:] != signs[:-1]))


class GenericKinematicMonitorCore:
    """Monitors ONLY public proprioception (14D qpos, EE xyz, gripper apertures); zero task logic."""

    def __init__(
        self,
        *,
        step_limit: int,
        earliest_step: int = 50,
        stall_window: int = 35,
        osc_min_reversals: int = 3,
        osc_max_aperture_span: float = 0.08,
        osc_vel_deadband_mm: float = 0.5,
    ) -> None:
        self.step_limit = max(1, int(step_limit))
        self.earliest_step = int(earliest_step)
        self.stall_window = int(stall_window)
        self.osc_min_reversals = int(osc_min_reversals)
        self.osc_max_aperture_span = float(osc_max_aperture_span)
        self.osc_vel_deadband_mm = float(osc_vel_deadband_mm)
        self.qpos_hist: deque[np.ndarray] = deque(maxlen=60)
        self.left_ee_hist: deque[np.ndarray] = deque(maxlen=60)
        self.right_ee_hist: deque[np.ndarray] = deque(maxlen=60)
        self.chunk_jumps: deque[float] = deque(maxlen=10)
        self._last_chunk_tail: np.ndarray | None = None
        self.step_count = 0

    def update(
        self,
        qpos: np.ndarray,
        left_ee_xyz_m: np.ndarray,
        right_ee_xyz_m: np.ndarray,
        *,
        new_chunk: np.ndarray | None = None,
    ) -> dict[str, Any]:
        q = np.asarray(qpos, dtype=np.float32).reshape(14)
        l_xyz = np.asarray(left_ee_xyz_m, dtype=np.float32).reshape(3)
        r_xyz = np.asarray(right_ee_xyz_m, dtype=np.float32).reshape(3)
        self.qpos_hist.append(q)
        self.left_ee_hist.append(l_xyz)
        self.right_ee_hist.append(r_xyz)
        self.step_count += 1

        if new_chunk is not None:
            ch = np.asarray(new_chunk, dtype=np.float32)
            if self._last_chunk_tail is not None and ch.ndim == 2 and ch.shape[1] == 14:
                self.chunk_jumps.append(float(np.linalg.norm(ch[0, :12] - self._last_chunk_tail[:12])))
            if ch.ndim == 2 and len(ch) > 0:
                self._last_chunk_tail = ch[-1].copy()

        feats = self.features()
        reason = None
        if self.step_count >= self.earliest_step and len(self.qpos_hist) >= self.stall_window:
            if (
                feats["left_ee_net_mm_w35"] < 4.0
                and feats["right_ee_net_mm_w35"] < 4.0
                and feats["max_aperture_span_w35"] < 0.03
            ):
                reason = "kinematic_quasi_static_stall"
            elif (
                len(self.qpos_hist) >= 50
                and feats["max_aperture_span_w50"] < self.osc_max_aperture_span
                and (
                    (
                        feats["left_ee_path_mm_w50"] > 80.0
                        and feats["left_ee_net_mm_w50"] < 8.0
                        and feats["left_axis_reversals_w50"] >= self.osc_min_reversals
                    )
                    or (
                        feats["right_ee_path_mm_w50"] > 80.0
                        and feats["right_ee_net_mm_w50"] < 8.0
                        and feats["right_axis_reversals_w50"] >= self.osc_min_reversals
                    )
                )
            ):
                reason = "kinematic_oscillation_loop"
            elif feats["gripper_flips_w50"] >= 3:
                reason = "kinematic_repeated_regrasp"

        return {"triggered": reason is not None, "reason": reason, "features": feats}

    def _ee_stats(self, hist: deque[np.ndarray], win: int) -> tuple[float, float]:
        if len(hist) < 2:
            return 0.0, 0.0
        arr = np.stack(list(hist)[-win:], axis=0)
        net_mm = float(np.linalg.norm(arr[-1] - arr[0]) * 1000.0)
        path_mm = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum() * 1000.0)
        return net_mm, path_mm

    def features(self) -> dict[str, float]:
        l_net35, l_path35 = self._ee_stats(self.left_ee_hist, self.stall_window)
        r_net35, r_path35 = self._ee_stats(self.right_ee_hist, self.stall_window)
        l_net50, l_path50 = self._ee_stats(self.left_ee_hist, 50)
        r_net50, r_path50 = self._ee_stats(self.right_ee_hist, 50)
        l_rev50 = principal_axis_sign_reversals(self.left_ee_hist, win=50, deadband_mm=self.osc_vel_deadband_mm)
        r_rev50 = principal_axis_sign_reversals(self.right_ee_hist, win=50, deadband_mm=self.osc_vel_deadband_mm)

        q_arr = np.stack(list(self.qpos_hist)[-50:], axis=0) if self.qpos_hist else np.zeros((1, 14), dtype=np.float32)
        q_w35 = q_arr[-self.stall_window :]
        q_vel_mean = (
            float(np.abs(np.diff(q_w35[:, [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]], axis=0)).mean())
            if len(q_w35) > 1
            else 0.0
        )
        l_ap_span35 = float(q_w35[:, 6].max() - q_w35[:, 6].min())
        r_ap_span35 = float(q_w35[:, 13].max() - q_w35[:, 13].min())
        l_ap_span50 = float(q_arr[:, 6].max() - q_arr[:, 6].min())
        r_ap_span50 = float(q_arr[:, 13].max() - q_arr[:, 13].min())
        l_flips = int(np.sum(np.abs(np.diff((q_arr[:, 6] > 0.49).astype(np.int8))) > 0)) if len(q_arr) > 1 else 0
        r_flips = int(np.sum(np.abs(np.diff((q_arr[:, 13] > 0.49).astype(np.int8))) > 0)) if len(q_arr) > 1 else 0
        last_jump = float(self.chunk_jumps[-1]) if self.chunk_jumps else 0.0

        return {
            "progress_ratio": float(self.step_count / self.step_limit),
            "left_ee_net_mm_w35": l_net35,
            "right_ee_net_mm_w35": r_net35,
            "left_ee_path_mm_w35": l_path35,
            "right_ee_path_mm_w35": r_path35,
            "left_ee_net_mm_w50": l_net50,
            "right_ee_net_mm_w50": r_net50,
            "left_ee_path_mm_w50": l_path50,
            "right_ee_path_mm_w50": r_path50,
            "left_axis_reversals_w50": float(l_rev50),
            "right_axis_reversals_w50": float(r_rev50),
            "qpos_vel_mean_w35": q_vel_mean,
            "left_aperture_now": float(q_arr[-1, 6]),
            "right_aperture_now": float(q_arr[-1, 13]),
            "max_aperture_span_w35": max(l_ap_span35, r_ap_span35),
            "max_aperture_span_w50": max(l_ap_span50, r_ap_span50),
            "gripper_flips_w50": float(l_flips + r_flips),
            "last_chunk_jump": last_jump,
            "step_count_norm": min(1.0, float(self.step_count / 1000.0)),
        }

    def feature_vector(self) -> np.ndarray:
        f = self.features()
        order = (
            "progress_ratio",
            "left_ee_net_mm_w35",
            "right_ee_net_mm_w35",
            "left_ee_path_mm_w35",
            "right_ee_path_mm_w35",
            "left_ee_net_mm_w50",
            "right_ee_net_mm_w50",
            "left_ee_path_mm_w50",
            "right_ee_path_mm_w50",
            "left_axis_reversals_w50",
            "right_axis_reversals_w50",
            "qpos_vel_mean_w35",
            "left_aperture_now",
            "right_aperture_now",
            "max_aperture_span_w35",
            "max_aperture_span_w50",
            "gripper_flips_w50",
            "last_chunk_jump",
            "step_count_norm",
        )
        return np.asarray([f[k] for k in order], dtype=np.float32)
