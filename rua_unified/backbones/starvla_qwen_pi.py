"""StarVLA-QwenPI System 1 Dual-Mode Backbone Adapter (LIBERO-Pro/Plus 4-in-1 & RoboDojo PIv3)."""

from __future__ import annotations

from rua_unified.backbones.base import DualModeBackboneAdapter


class StarVLAQwenPIAdapter(DualModeBackboneAdapter):
    """Wraps Qwen3-VL-4B + frozen PI flow-matching action head with VLM-only surgical LoRA & endogenous tap."""

    family_name = "StarVLA-QwenPI"

    def vlm_linear_suffixes(self) -> tuple[str, ...]:
        return ("q_proj", "k_proj", "v_proj", "o_proj")

    def extra_forbidden_substrings(self) -> tuple[str, ...]:
        return ("pi_head", "flow_matching", "dit_blocks", "time_mlp", "action_in_proj", "action_out_proj")
