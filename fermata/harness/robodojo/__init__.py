"""RoboDojo harness: Zero-Drift Dual-Mode Harness for Dual ARX-X5 (RoboDojo Plan B).

Strictly public-observation compliant:
- Pure RGB (640x480 native / 448x448 VLM / 224x224 depth) + public 14D proprioception + public camera matrices.
- Zero simulator privileged GT, zero human task notes, zero task name branching.
- Gate 0 bit-exact zero drift (`disable_adapter() == 0.0`) with concurrency-safe blake2b rolling flow noise.
"""

from __future__ import annotations

__all__ = [
    "arx_kinematics",
    "compute_sandbox",
    "dual_server",
    "embodiment",
    "ground",
    "grounder",
    "handoff",
    "lora_targets",
    "metric_depth",
    "monitor",
    "msgpack_client",
    "perception_server",
    "preground_scene",
    "primitives",
    "primitives_base",
    "protocol",
    "protocol_base",
    "rolling_noise",
    "router",
    "wallx_server",
]
