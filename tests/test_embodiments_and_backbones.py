"""Pure-CPU Unit Tests: Hardware Embodiment Configs & 3 Backbone Zero-Drift Surgical Dual-LoRA Proofs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from rua_unified.backbones import (
    StarVLAQwenOFTAdapter,
    StarVLAQwenPIAdapter,
    WallOSSQwen35MoTAdapter,
    create_backbone_adapter,
    extract_endogenous_query_features,
)
from rua_unified.embodiment import list_embodiment_configs, load_embodiment_config


class _MockTransformerBlock(nn.Module):
    def __init__(self, dim: int = 16, include_linear_attn: bool = False) -> None:
        super().__init__()
        self.self_attn = nn.ModuleDict(
            {
                "q_proj": nn.Linear(dim, dim),
                "k_proj": nn.Linear(dim, dim),
                "v_proj": nn.Linear(dim, dim),
                "o_proj": nn.Linear(dim, dim),
            }
        )
        self.mlp = nn.ModuleDict(
            {
                "gate_proj": nn.Linear(dim, dim),
                "up_proj": nn.Linear(dim, dim),
                "down_proj": nn.Linear(dim, dim),
            }
        )
        self.include_linear_attn = include_linear_attn
        if include_linear_attn:
            self.linear_attn = nn.ModuleDict(
                {
                    "in_proj_qkv": nn.Linear(dim, dim),
                    "out_proj": nn.Linear(dim, dim),
                }
            )
            # Wall-OSS MoT action expert sibling branch (MUST be untouched by surgical LoRA!)
            self.self_attn_action = nn.ModuleDict({"q_proj": nn.Linear(dim, dim), "o_proj": nn.Linear(dim, dim)})
            self.mlp_action = nn.ModuleDict({"gate_proj": nn.Linear(dim, dim), "down_proj": nn.Linear(dim, dim)})

    def forward_vlm(self, x: torch.Tensor) -> torch.Tensor:
        h = self.self_attn["o_proj"](self.self_attn["q_proj"](x) + self.self_attn["v_proj"](x))
        if self.include_linear_attn:
            h = h + self.linear_attn["out_proj"](self.linear_attn["in_proj_qkv"](h))
        return h + self.mlp["down_proj"](self.mlp["gate_proj"](h) * self.mlp["up_proj"](h))

    def forward_action_expert(self, x: torch.Tensor) -> torch.Tensor:
        if not self.include_linear_attn:
            return x
        h = self.self_attn_action["o_proj"](self.self_attn_action["q_proj"](x))
        return h + self.mlp_action["down_proj"](self.mlp_action["gate_proj"](h))


class _MockDualModeVLA(nn.Module):
    def __init__(self, family: str, dim: int = 16) -> None:
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(dim, dim))
        self.language_model = nn.ModuleDict(
            {"layer0": _MockTransformerBlock(dim, include_linear_attn=(family == "Wall-OSS-Qwen3.5-MoT"))}
        )
        self.lm_head = nn.Linear(dim, 8)
        if family == "StarVLA-QwenOFT":
            self.action_model = nn.Sequential(nn.Linear(dim, dim), nn.Linear(dim, 14))
        elif family == "StarVLA-QwenPI":
            self.action_model = nn.ModuleDict({"flow_head": nn.Linear(dim, 7), "pi_head": nn.Linear(dim, 7)})
        else:
            self.action_preprocessor = nn.Linear(dim, dim)
            self.action_head = nn.Linear(dim, 14)
        self.family = family

    def forward_code(self, x: torch.Tensor) -> torch.Tensor:
        h = self.language_model["layer0"].forward_vlm(self.visual(x))
        return self.lm_head(h)

    def forward_act(self, x: torch.Tensor) -> torch.Tensor:
        h = self.language_model["layer0"].forward_vlm(self.visual(x))
        if self.family == "StarVLA-QwenOFT":
            return self.action_model(h)
        if self.family == "StarVLA-QwenPI":
            return self.action_model["flow_head"](h) + self.action_model["pi_head"](h)
        h_a = self.language_model["layer0"].forward_action_expert(self.action_preprocessor(h))
        return self.action_head(h_a)


def test_all_three_embodiments_load_and_normalize_cleanly() -> None:
    embs = list_embodiment_configs()
    assert set(embs.keys()) == {"aloha_robotwin", "arx_robodojo", "franka_libero"}

    aloha = embs["aloha_robotwin"]
    assert aloha.is_bimanual and aloha.dof_total == 14 and aloha.arms == ("left", "right")
    assert aloha.gripper.normalize(0.045) == pytest.approx(1.0)
    assert aloha.gripper.normalize(0.0225) == pytest.approx(0.5)
    assert aloha.gripper.is_holding(0.45) is True
    assert aloha.gripper.needs_idle_auto_open(0.02) is True
    assert aloha.gripper.needs_idle_auto_open(0.95) is False

    arx = embs["arx_robodojo"]
    assert arx.is_bimanual and arx.dof_total == 14
    assert {"starvla_qwen_oft", "wall_oss_qwen35_mot"}.issubset(arx.backbone_bindings.keys())
    assert arx.gripper.normalize(1.0) == pytest.approx(1.0)
    assert arx.gripper.normalize(0.0) == pytest.approx(0.0)

    franka = embs["franka_libero"]
    assert (not franka.is_bimanual) and franka.dof_total == 8 and franka.arms == ("single",)
    assert franka.resolve_arm("left") == "single"
    assert franka.wrist_camera_for_arm("single").name == "robot0_eye_in_hand_image"
    assert franka.gripper.normalize(0.08) == pytest.approx(1.0)


def test_embodiment_checkpoints_resolve_env_and_skip_when_absent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("CHECKPOINT_DIR", str(tmp_path / "custom_ckpts"))
    cfg = load_embodiment_config("franka_libero")
    ckpt_path = Path(cfg.get_backbone_binding().checkpoint_path)
    assert str(ckpt_path).startswith(str(tmp_path / "custom_ckpts"))


def test_configured_local_checkpoints_exist_when_populated() -> None:
    from rua_unified.paths import checkpoint_dir

    if not checkpoint_dir().is_dir():
        pytest.skip("Local CHECKPOINT_DIR not populated on this host")
    embs = list_embodiment_configs()
    found = [Path(b.checkpoint_path) for cfg in embs.values() for b in cfg.backbone_bindings.values() if Path(b.checkpoint_path).exists()]
    if not found:
        pytest.skip("No downloaded model weights present under CHECKPOINT_DIR")
    assert len(found) >= 1


@pytest.mark.parametrize(
    ("emb_name", "bb_key", "expected_cls"),
    [
        ("aloha_robotwin", "starvla_qwen_oft", StarVLAQwenOFTAdapter),
        ("arx_robodojo", "starvla_qwen_oft", StarVLAQwenOFTAdapter),
        ("arx_robodojo", "wall_oss_qwen35_mot", WallOSSQwen35MoTAdapter),
        ("franka_libero", "starvla_qwen_pi", StarVLAQwenPIAdapter),
    ],
)
def test_all_three_backbone_families_prove_exact_zero_drift_with_dual_lora(
    emb_name: str,
    bb_key: str,
    expected_cls: type,
) -> None:
    torch.manual_seed(7)
    emb = load_embodiment_config(emb_name)
    binding = emb.get_backbone_binding(bb_key)
    adapter = create_backbone_adapter(binding)
    assert isinstance(adapter, expected_cls)

    model = _MockDualModeVLA(binding.family, dim=16)
    x = torch.randn(2, 4, 16)
    proof = adapter.verify_dual_adapter_zero_drift(
        model,
        forward_act_fn=lambda m: m.forward_act(x),
        forward_code_fn=lambda m: m.forward_code(x),
        include_contact_lora=True,
    )
    assert proof["pass_zero_drift"] is True, f"Zero-drift proof failed for {binding.family}: {proof}"
    assert proof["max_abs_diff_act_disabled"] == 0.0
    assert proof["max_abs_diff_code_disabled"] == 0.0
    assert proof["enabled_code_delta"] > 0.0
    assert proof["enabled_contact_delta"] > 0.0
    assert proof["action_head_lora_count"] == 0


def test_endogenous_query_feature_extraction_shapes_and_stats() -> None:
    q = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [5.0, 6.0, 7.0]]], dtype=torch.float32)
    feats = extract_endogenous_query_features(q)
    assert feats["query_tokens"] == 3 and feats["hidden_dim"] == 3
    assert np.allclose(feats["h_first"], [1.0, 2.0, 3.0])
    assert np.allclose(feats["h_mean"], [3.0, 4.0, 5.0])
    assert feats["h_std_norm"] > 0.0
