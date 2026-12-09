"""Fermata harness: Universal RGB-only recovery harness fusing four lossless mechanisms.

1. Pure-RGB multi-source geometrically calibrated metric depth (FK + Head-Wrist Stereo + Dynamic Tabletop RANSAC).
2. Pre-decision Turn-0 structured 3D scene injection ([PRE-GROUNDED 3D SCENE]).
3. Closed-loop 4-hook universal tool bank (grasp aperture self-check retry, batched IK neighborhood search,
   occupied-arm guard + non-holding idle-arm gripper hygiene, 0-perturbation direct_keep).
4. Closed-loop step_vla(steps) sub-tool running the frozen System 1 policy inside System 2.
"""

from __future__ import annotations

__all__ = [
    "HARNESS_VERSION",
]

HARNESS_VERSION = "fermata-1.0"
