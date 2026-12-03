"""StarVLA-QwenOFT System 1 Dual-Mode Backbone Adapter (RoboTwin 2.0 140K & RoboDojo Plan A VLAct)."""

from __future__ import annotations

from rua_unified.backbones.base import DualModeBackboneAdapter


class StarVLAQwenOFTAdapter(DualModeBackboneAdapter):
    """Wraps Qwen3-VL-4B + frozen OFT action_model with VLM-only attention LoRA & 50-token action_queries tap."""

    family_name = "StarVLA-QwenOFT"

    def vlm_linear_suffixes(self) -> tuple[str, ...]:
        return ("q_proj", "k_proj", "v_proj", "o_proj")

    def extra_forbidden_substrings(self) -> tuple[str, ...]:
        return ("oft_head", "action_model", "proprio_encoder")
