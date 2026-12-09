"""Embodiment-normalized Public Kinematic Monitor (19D canonical features + 3D trigger reason).

Operates strictly on public proprioception (qpos, EE xyz, normalized gripper apertures) using shared
thresholds from `configs/default_hyperparams.yaml` — works identically for bimanual and single-arm robots.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from fermata.embodiment import EmbodimentConfig, load_shared_hyperparams

TRIGGER_REASONS: tuple[str, ...] = (
    "kinematic_quasi_static_stall",
    "kinematic_oscillation_loop",
    "kinematic_repeated_regrasp",
)


def encode_trigger_reason_3d(reason: str | None) -> np.ndarray:
    vec = np.zeros(3, dtype=np.float32)
    if reason in TRIGGER_REASONS:
        vec[TRIGGER_REASONS.index(reason)] = 1.0
    return vec


def principal_axis_sign_reversals(hist: deque[np.ndarray], win: int = 50, deadband_mm: float = 0.5) -> int:
    if len(hist) < 4:
        return 0
    arr = np.stack(list(hist)[-win:], axis=0).astype(np.float64) * 1000.0
    centered = arr - arr.mean(axis=0, keepdims=True)
    if float(np.linalg.norm(centered)) < 1e-3:
        return 0
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    vel_proj = np.diff(arr, axis=0) @ vt[0]
    active = vel_proj[np.abs(vel_proj) >= float(deadband_mm)]
    if len(active) < 2:
        return 0
    signs = np.sign(active)
    return int(np.sum(signs[1:] != signs[:-1]))


def compute_normalized_chunk_kinematics_8d(
    chunk: np.ndarray,
    qpos_now: np.ndarray,
    embodiment: EmbodimentConfig,
) -> np.ndarray:
    """Compute canonical 8D predicted-chunk kinematics independent of robot DoF (7D or 14D)."""
    ch = np.asarray(chunk, dtype=np.float32)
    if ch.ndim != 2 or len(ch) < 2:
        return np.zeros(8, dtype=np.float32)
    q_now = np.asarray(qpos_now, dtype=np.float32).reshape(-1)
    dim = min(ch.shape[1], len(q_now))
    step_diffs = np.linalg.norm(np.diff(ch[:, :dim], axis=0), axis=1)
    path_len = float(step_diffs.sum())
    net_disp = float(np.linalg.norm(ch[-1, :dim] - ch[0, :dim]))
    init_jump = float(np.linalg.norm(ch[0, :dim] - q_now[:dim]))
    mean_vel = float(step_diffs.mean())
    max_vel = float(step_diffs.max())
    straightness = float(net_disp / max(1e-5, path_len))
    g_idxs = [idx for idx in embodiment.gripper_joint_indices().values() if idx < ch.shape[1]]
    if g_idxs:
        g_spans = [float(ch[:, idx].max() - ch[:, idx].min()) for idx in g_idxs]
        g_span_max = float(max(g_spans))
        g_end_mean = float(np.mean([embodiment.gripper.normalize(float(ch[-1, idx])) for idx in g_idxs]))
    else:
        g_span_max, g_end_mean = 0.0, 0.5
    return np.array(
        [path_len, net_disp, init_jump, mean_vel, max_vel, straightness, g_span_max, g_end_mean],
        dtype=np.float32,
    )


class UniversalKinematicMonitor:
    """Canonical 19D public kinematic monitor shared across all embodiments and benchmarks."""

    def __init__(
        self,
        embodiment: EmbodimentConfig,
        *,
        step_limit: int,
        hyperparams: dict[str, Any] | None = None,
    ) -> None:
        self.embodiment = embodiment
        self.step_limit = max(1, int(step_limit))
        hp = (hyperparams or load_shared_hyperparams())["monitor"]
        self.earliest_step = int(hp["earliest_step"])
        self.stall_window = int(hp["stall_window"])
        self.osc_window = int(hp["osc_window"])
        self.cooldown_steps = int(hp["cooldown_steps"])
        self.max_trigger_progress_ratio = float(hp["max_trigger_progress_ratio"])
        self.stall_net_mm = float(hp["stall_net_mm"])
        self.stall_aperture_span = float(hp["stall_aperture_span"])
        self.osc_min_reversals = int(hp["osc_min_reversals"])
        self.osc_path_mm = float(hp["osc_path_mm"])
        self.osc_net_mm = float(hp["osc_net_mm"])
        self.osc_max_aperture_span = float(hp["osc_max_aperture_span"])
        self.osc_vel_deadband_mm = float(hp["osc_vel_deadband_mm"])
        self.regrasp_min_flips = int(hp["regrasp_min_flips"])

        self.q_hist: deque[np.ndarray] = deque(maxlen=60)
        self.ee_hist_a: deque[np.ndarray] = deque(maxlen=60)
        self.ee_hist_b: deque[np.ndarray] = deque(maxlen=60)
        self.ap_hist_a: deque[float] = deque(maxlen=60)
        self.ap_hist_b: deque[float] = deque(maxlen=60)
        self.chunk_jumps: deque[float] = deque(maxlen=10)
        self._last_chunk_tail: np.ndarray | None = None
        self.step_count = 0
        self.last_trigger_step = -9999

    def update(
        self,
        qpos: np.ndarray,
        ee_xyz_by_arm_m: dict[str, np.ndarray],
        norm_aperture_by_arm: dict[str, float],
        *,
        new_chunk: np.ndarray | None = None,
    ) -> dict[str, Any]:
        q = np.asarray(qpos, dtype=np.float32).reshape(-1)
        arms = self.embodiment.arms
        a0 = arms[0]
        a1 = arms[1] if len(arms) > 1 else arms[0]
        ee_a = np.asarray(ee_xyz_by_arm_m[a0], dtype=np.float32).reshape(3)
        ee_b = np.asarray(ee_xyz_by_arm_m[a1], dtype=np.float32).reshape(3)
        ap_a = float(np.clip(norm_aperture_by_arm[a0], 0.0, 1.0))
        ap_b = float(np.clip(norm_aperture_by_arm[a1], 0.0, 1.0))

        self.q_hist.append(q)
        self.ee_hist_a.append(ee_a)
        self.ee_hist_b.append(ee_b)
        self.ap_hist_a.append(ap_a)
        self.ap_hist_b.append(ap_b)
        self.step_count += 1

        if new_chunk is not None:
            ch = np.asarray(new_chunk, dtype=np.float32)
            if self._last_chunk_tail is not None and ch.ndim == 2 and ch.shape[1] == len(self._last_chunk_tail):
                self.chunk_jumps.append(float(np.linalg.norm(ch[0] - self._last_chunk_tail)))
            if ch.ndim == 2 and len(ch) > 0:
                self._last_chunk_tail = ch[-1].copy()

        feats = self.features()
        raw_reason: str | None = None
        if self.step_count >= self.earliest_step and len(self.q_hist) >= self.stall_window:
            if (
                feats["arm0_ee_net_mm_w35"] < self.stall_net_mm
                and feats["arm1_ee_net_mm_w35"] < self.stall_net_mm
                and feats["max_aperture_span_w35"] < self.stall_aperture_span
            ):
                raw_reason = "kinematic_quasi_static_stall"
            elif (
                len(self.q_hist) >= self.osc_window
                and feats["max_aperture_span_w50"] < self.osc_max_aperture_span
                and (
                    (
                        feats["arm0_ee_path_mm_w50"] > self.osc_path_mm
                        and feats["arm0_ee_net_mm_w50"] < self.osc_net_mm
                        and feats["arm0_axis_reversals_w50"] >= self.osc_min_reversals
                    )
                    or (
                        feats["arm1_ee_path_mm_w50"] > self.osc_path_mm
                        and feats["arm1_ee_net_mm_w50"] < self.osc_net_mm
                        and feats["arm1_axis_reversals_w50"] >= self.osc_min_reversals
                    )
                )
            ):
                raw_reason = "kinematic_oscillation_loop"
            elif feats["gripper_flips_w50"] >= self.regrasp_min_flips:
                raw_reason = "kinematic_repeated_regrasp"

        step_idx = self.step_count - 1
        allow_trig = (
            raw_reason is not None
            and feats["progress_ratio"] <= self.max_trigger_progress_ratio
            and (step_idx - self.last_trigger_step >= self.cooldown_steps)
        )
        if allow_trig:
            self.last_trigger_step = step_idx
        return {
            "triggered": bool(allow_trig),
            "reason": raw_reason if allow_trig else None,
            "raw_reason": raw_reason,
            "features": feats,
            "feature_vector": self.feature_vector(),
        }

    @staticmethod
    def _ee_stats(hist: deque[np.ndarray], win: int) -> tuple[float, float]:
        if len(hist) < 2:
            return 0.0, 0.0
        arr = np.stack(list(hist)[-win:], axis=0)
        net_mm = float(np.linalg.norm(arr[-1] - arr[0]) * 1000.0)
        path_mm = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum() * 1000.0)
        return net_mm, path_mm

    def features(self) -> dict[str, float]:
        a_net35, a_path35 = self._ee_stats(self.ee_hist_a, self.stall_window)
        b_net35, b_path35 = self._ee_stats(self.ee_hist_b, self.stall_window)
        a_net50, a_path50 = self._ee_stats(self.ee_hist_a, self.osc_window)
        b_net50, b_path50 = self._ee_stats(self.ee_hist_b, self.osc_window)
        a_rev50 = principal_axis_sign_reversals(self.ee_hist_a, win=self.osc_window, deadband_mm=self.osc_vel_deadband_mm)
        b_rev50 = principal_axis_sign_reversals(self.ee_hist_b, win=self.osc_window, deadband_mm=self.osc_vel_deadband_mm)

        q_w35 = np.stack(list(self.q_hist)[-self.stall_window :], axis=0) if self.q_hist else np.zeros((1, 1), dtype=np.float32)
        q_vel_mean = float(np.abs(np.diff(q_w35, axis=0)).mean()) if len(q_w35) > 1 else 0.0

        ap_a50 = np.asarray(list(self.ap_hist_a)[-self.osc_window :] or [1.0], dtype=np.float32)
        ap_b50 = np.asarray(list(self.ap_hist_b)[-self.osc_window :] or [1.0], dtype=np.float32)
        ap_a35 = ap_a50[-self.stall_window :]
        ap_b35 = ap_b50[-self.stall_window :]

        span35 = max(float(ap_a35.max() - ap_a35.min()), float(ap_b35.max() - ap_b35.min()))
        span50 = max(float(ap_a50.max() - ap_a50.min()), float(ap_b50.max() - ap_b50.min()))
        flips_a = int(np.sum(np.abs(np.diff((ap_a50 > 0.5).astype(np.int8))) > 0)) if len(ap_a50) > 1 else 0
        flips_b = int(np.sum(np.abs(np.diff((ap_b50 > 0.5).astype(np.int8))) > 0)) if len(ap_b50) > 1 else 0
        flips = flips_a if len(self.embodiment.arms) == 1 else (flips_a + flips_b)
        last_jump = float(self.chunk_jumps[-1]) if self.chunk_jumps else 0.0

        if len(self.embodiment.arms) == 1:
            # Single-arm embodiment: the second-arm slots are absent (0.0), never a copy of arm 0.
            b_net35 = b_path35 = b_net50 = b_path50 = 0.0
            b_rev50 = 0
            span35 = float(ap_a35.max() - ap_a35.min())
            span50 = float(ap_a50.max() - ap_a50.min())
            ap_b_now = 0.0
        else:
            ap_b_now = float(ap_b50[-1])
        return {
            "progress_ratio": float(self.step_count / self.step_limit),
            "arm0_ee_net_mm_w35": a_net35,
            "arm1_ee_net_mm_w35": b_net35,
            "arm0_ee_path_mm_w35": a_path35,
            "arm1_ee_path_mm_w35": b_path35,
            "arm0_ee_net_mm_w50": a_net50,
            "arm1_ee_net_mm_w50": b_net50,
            "arm0_ee_path_mm_w50": a_path50,
            "arm1_ee_path_mm_w50": b_path50,
            "arm0_axis_reversals_w50": float(a_rev50),
            "arm1_axis_reversals_w50": float(b_rev50),
            "qpos_vel_mean_w35": q_vel_mean,
            "arm0_aperture_now": float(ap_a50[-1]),
            "arm1_aperture_now": ap_b_now,
            "max_aperture_span_w35": span35,
            "max_aperture_span_w50": span50,
            "gripper_flips_w50": float(flips),
            "chunk_boundary_jump": last_jump,
            "arms_count_norm": float(len(self.embodiment.arms) / 2.0),
        }

    def feature_vector(self) -> np.ndarray:
        f = self.features()
        keys = (
            "progress_ratio",
            "arm0_ee_net_mm_w35",
            "arm1_ee_net_mm_w35",
            "arm0_ee_path_mm_w35",
            "arm1_ee_path_mm_w35",
            "arm0_ee_net_mm_w50",
            "arm1_ee_net_mm_w50",
            "arm0_ee_path_mm_w50",
            "arm1_ee_path_mm_w50",
            "arm0_axis_reversals_w50",
            "arm1_axis_reversals_w50",
            "qpos_vel_mean_w35",
            "arm0_aperture_now",
            "arm1_aperture_now",
            "max_aperture_span_w35",
            "max_aperture_span_w50",
            "gripper_flips_w50",
            "chunk_boundary_jump",
            "arms_count_norm",
        )
        return np.asarray([f[k] for k in keys], dtype=np.float32)
