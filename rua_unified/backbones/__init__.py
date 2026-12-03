"""Unified System 1 Backbone Adapter Registry (StarVLA-QwenOFT, StarVLA-QwenPI, Wall-OSS-Qwen3.5-MoT)."""

from __future__ import annotations

from rua_unified.backbones.base import (
    DualModeBackboneAdapter,
    FORBIDDEN_ACTION_SUBSTRINGS,
    SurgicalDualLoRAWrapper,
    VLM_LINEAR_SUFFIXES,
    discover_surgical_vlm_lora_targets,
    extract_endogenous_query_features,
    is_forbidden_action_module,
)
from rua_unified.backbones.starvla_qwen_oft import StarVLAQwenOFTAdapter
from rua_unified.backbones.starvla_qwen_pi import StarVLAQwenPIAdapter
from rua_unified.backbones.wall_oss_qwen35_mot import WallOSSQwen35MoTAdapter
from rua_unified.embodiment import BackboneBinding

BACKBONE_REGISTRY: dict[str, type[DualModeBackboneAdapter]] = {
    "StarVLA-QwenOFT": StarVLAQwenOFTAdapter,
    "StarVLA-QwenPI": StarVLAQwenPIAdapter,
    "Wall-OSS-Qwen3.5-MoT": WallOSSQwen35MoTAdapter,
}


def create_backbone_adapter(binding: BackboneBinding) -> DualModeBackboneAdapter:
    """Instantiate the backbone adapter declared in an EmbodimentConfig (zero benchmark branching)."""
    cls = BACKBONE_REGISTRY.get(binding.family)
    if cls is None:
        raise ValueError(f"Unsupported backbone family {binding.family!r}; registered={sorted(BACKBONE_REGISTRY)}")
    return cls(binding)


__all__ = [
    "BACKBONE_REGISTRY",
    "DualModeBackboneAdapter",
    "FORBIDDEN_ACTION_SUBSTRINGS",
    "SurgicalDualLoRAWrapper",
    "StarVLAQwenOFTAdapter",
    "StarVLAQwenPIAdapter",
    "VLM_LINEAR_SUFFIXES",
    "WallOSSQwen35MoTAdapter",
    "create_backbone_adapter",
    "discover_surgical_vlm_lora_targets",
    "extract_endogenous_query_features",
    "is_forbidden_action_module",
]
