"""Wall-OSS-Qwen3.5-MoT System 1 Dual-Mode Backbone Adapter (RoboDojo Plan B MoT + 4-loop Residual Refiner)."""

from __future__ import annotations

from rua_unified.backbones.base import DualModeBackboneAdapter


class WallOSSQwen35MoTAdapter(DualModeBackboneAdapter):
    """Wraps Qwen3.5 MoT + frozen action_expert/refiner with VLM-only surgical LoRA (0 action-expert overlap)."""

    family_name = "Wall-OSS-Qwen3.5-MoT"

    def vlm_linear_suffixes(self) -> tuple[str, ...]:
        return (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "in_proj_qkv",
            "in_proj_z",
            "in_proj_b",
            "in_proj_a",
            "out_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        )

    def extra_forbidden_substrings(self) -> tuple[str, ...]:
        return ("_action", "action_expert", "action_preprocessor", "action_proj", "refiner", "flow_net")
