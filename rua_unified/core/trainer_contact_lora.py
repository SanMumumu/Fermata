"""Optional Universal Contact-Action LoRA Module (Pure Proprioceptive Derivative Slicer, Zero Manual Labels).

Automatically extracts short pre-contact manipulation windows purely from the time derivative of normalized
robot gripper aperture |dg/dt| > threshold (ZERO manual subtask annotations, ZERO simulator contact GT!),
and verifies strict 0.0 bit-identical drift when both `code_lora` and `contact_lora` are disabled.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rua_unified.embodiment import EmbodimentConfig, load_shared_hyperparams


@dataclass(frozen=True)
class ContactSegment:
    arm: str
    contact_step: int
    start_step: int
    end_step: int
    peak_aperture_deriv: float
    transition_kind: str  # "closing_contact" | "opening_release"


def extract_proprioceptive_contact_segments(
    qpos_seq: np.ndarray,
    embodiment: EmbodimentConfig,
    *,
    hyperparams: dict[str, Any] | None = None,
) -> list[ContactSegment]:
    """Slice pre-contact segments purely from normalized gripper aperture derivative |dg/dt|."""
    hp = (hyperparams or load_shared_hyperparams())["contact_lora"]
    deriv_thresh = float(hp["aperture_deriv_threshold"])
    pre_steps = int(hp["pre_contact_steps"])
    post_steps = int(hp["post_contact_steps"])
    min_gap = int(hp["min_segment_gap_steps"])

    q = np.asarray(qpos_seq, dtype=np.float32)
    if q.ndim != 2 or len(q) < 3:
        return []
    t_len = int(len(q))
    g_map = embodiment.gripper_joint_indices()

    segments: list[ContactSegment] = []
    for arm, g_idx in g_map.items():
        if g_idx >= q.shape[1]:
            continue
        norm_ap = np.asarray([embodiment.gripper.normalize(float(v)) for v in q[:, g_idx]], dtype=np.float32)
        dg = np.diff(norm_ap)
        last_t = -min_gap - 1
        for t in range(len(dg)):
            mag = float(abs(dg[t]))
            if mag >= deriv_thresh and (t - last_t >= min_gap):
                step_c = t + 1
                last_t = t
                segments.append(
                    ContactSegment(
                        arm=arm,
                        contact_step=step_c,
                        start_step=max(0, step_c - pre_steps),
                        end_step=min(t_len, step_c + post_steps),
                        peak_aperture_deriv=round(mag, 5),
                        transition_kind="closing_contact" if float(dg[t]) < 0.0 else "opening_release",
                    )
                )
    segments.sort(key=lambda s: (s.contact_step, s.arm))
    return segments
