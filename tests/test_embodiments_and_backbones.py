"""Pure-CPU Unit Tests: Hardware Embodiment Configs & 3 Backbone Zero-Drift Surgical Dual-LoRA Proofs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from fermata.backbones import (
    StarVLAQwenOFTAdapter,
    StarVLAQwenPIAdapter,
    WallOSSQwen35MoTAdapter,
    create_backbone_adapter,
    extract_endogenous_query_features,
)
from fermata.embodiment import list_embodiment_configs, load_embodiment_config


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
    from fermata.paths import checkpoint_dir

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


# --------------------------------------------------------------------------------------------
# Regression: LIBERO-family runners must bind the single-arm `franka_libero` embodiment everywhere
# (monitor, executor, router features) and never fall back to / duplicate into a bimanual layout.
# --------------------------------------------------------------------------------------------
def _single_arm_obs(step: int, *, aperture: float = 1.0):
    from benchmarks.common.adapter import PublicObservation

    qpos = np.r_[np.linspace(-0.2, 0.2, 7) + 0.001 * step, aperture].astype(np.float32)
    return PublicObservation(images={}, instruction="probe", qpos=qpos,
                             ee_xyz_m={"arm": np.array([0.1, 0.0, 1.0 + 0.0005 * step])},
                             gripper={"arm": aperture}, step=step)


@pytest.mark.parametrize("module_name, cls_name", [
    ("benchmarks.libero_pro.adapter", "LiberoProAdapter"),
    ("benchmarks.libero_plus.adapter", "LiberoPlusAdapter"),
])
def test_libero_runners_bind_single_arm_franka(module_name: str, cls_name: str) -> None:
    import importlib

    from benchmarks.common.libero_mujoco import LiberoMujocoAdapter
    from benchmarks.common.policy import KinematicFailureMonitor, LinearStateForkingRouter, env_embodiment_id

    cls = getattr(importlib.import_module(module_name), cls_name)
    env = cls(["libero_spatial"], libero_module="libero_module_that_is_never_imported_here")
    assert isinstance(env, LiberoMujocoAdapter)
    # executor binding (Agent-mode tool execution reads env.embodiment)
    assert env_embodiment_id(env) == "franka_libero"
    assert env.embodiment.embodiment_id == "franka_libero" and len(env.embodiment.arms) == 1
    assert env.lib is None and env.bench is None, "LIBERO must be imported lazily"

    # monitor binding
    mon = KinematicFailureMonitor.for_env(env, step_limit=220)
    assert mon.embodiment_id == "franka_libero"
    assert mon.embodiment.arms == env.embodiment.arms and len(mon.embodiment.arms) == 1
    assert mon.proprio_dim == 8  # 7 public joint positions + one gripper aperture
    for t in range(60):
        mon.update(_single_arm_obs(t))

    # router-feature binding
    feats = mon.features()
    assert feats.ndim == 1 and feats.shape[0] == 19
    names = mon.impl.feature_names() if hasattr(mon.impl, "feature_names") else None
    arms_norm = float(feats[names.index("arms_count_norm")]) if names else float(feats[-1])
    assert arms_norm == pytest.approx(0.5), "router features must encode exactly one arm"
    for i in (2, 4, 6, 8, 10, 13):  # every arm1_* slot is absent for a single arm (no duplication)
        assert feats[i] == 0.0
    assert feats[12] == pytest.approx(1.0)  # arm0 aperture comes from the single Franka gripper
    head = {"w": [0.0] * feats.shape[0], "b": 0.0, "threshold": 0.0}
    assert isinstance(LinearStateForkingRouter(head).advantage(feats), float)


def test_monitor_refuses_silent_bimanual_fallback_and_arm_duplication() -> None:
    from benchmarks.common.policy import KinematicFailureMonitor

    with pytest.raises((ValueError, TypeError)):
        KinematicFailureMonitor(220, embodiment=None)
    bimanual = KinematicFailureMonitor(220, embodiment="aloha_robotwin")
    single = _single_arm_obs(0)
    single.qpos = np.zeros(14, dtype=np.float32)
    with pytest.raises(ValueError, match="refusing to duplicate"):
        bimanual.update(single)
    franka = KinematicFailureMonitor(220, embodiment="franka_libero")
    with pytest.raises(ValueError):
        franka.update(_single_arm_obs(0).__class__(images={}, instruction="", qpos=np.zeros(14, np.float32),
                                                   ee_xyz_m={"arm": np.zeros(3)}, gripper={"arm": 1.0}, step=0))


def test_libero_module_is_imported_dynamically(tmp_path, monkeypatch) -> None:
    pkg = tmp_path / "fake_libero_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("def get_libero_path(kind):\n    return '/bddl'\n")
    (pkg / "benchmark.py").write_text(
        "class _Task:\n    problem_folder='p'; bddl_file='b.bddl'; language='do it'\n"
        "class _Suite:\n    n_tasks=1\n    def get_task(self, i): return _Task()\n"
        "    def get_task_init_states(self, i): return [0, 1]\n"
        "def get_benchmark_dict():\n    return {'libero_spatial': _Suite}\n")
    (pkg / "envs.py").write_text(
        "class OffScreenRenderEnv:\n    def __init__(self, **kw): self.kw = kw\n    def seed(self, s): self.s = s\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("FERMATA_LIBERO_MODULE", "fake_libero_pkg")
    from benchmarks.libero_plus.adapter import LiberoPlusAdapter

    env = LiberoPlusAdapter(["libero_spatial"])
    assert env.libero_module == "fake_libero_pkg"
    assert env.task_names() == ["libero_spatial/0"] and env.num_init_states("libero_spatial/0") == 2
    sim, lang = env.make_env("libero_spatial", 0, seed=3)
    assert type(sim).__module__ == "fake_libero_pkg.envs" and lang == "do it"
    monkeypatch.delenv("FERMATA_LIBERO_MODULE")
    monkeypatch.setenv("RUA_LIBERO_MODULE", "fake_libero_pkg")
    assert LiberoPlusAdapter(["libero_spatial"]).libero_module == "fake_libero_pkg"


def test_libero_checkpoint_matrix_is_locked() -> None:
    import argparse

    from benchmarks.common.libero_protocol import apply_track_defaults, check_protocol, resolve_track

    pro = resolve_track("libero_pro")
    assert pro["hf_repo"] == "StarVLA/Qwen3-VL-OFT-LIBERO-4in1" and pro["backbone"] == "starvla_qwen_oft"
    assert resolve_track("libero_pro", "pi_ablation")["rolling_noise"] is True
    plus_a, plus_b = resolve_track("libero_plus", "A"), resolve_track("libero_plus", "B")
    assert resolve_track("libero_plus")["track"] == "A"
    assert plus_a["hf_repo"] == "StarVLA/VLAct_Qwen3PI_Libero_Plus_Finetune" and plus_a["rolling_noise"] is True
    assert plus_b["hf_repo"] == "StarVLA/Qwen3-VL-OFT-LIBERO-4in1"
    with pytest.raises(ValueError, match="Protocol violation"):
        check_protocol("libero_pro", "/ckpt/VLAct_Qwen3PI_Libero_Plus_Finetune")
    check_protocol("libero_plus", "/ckpt/VLAct_Qwen3PI_Libero_Plus_Finetune")
    args = argparse.Namespace(track=None, backbone=None, checkpoint=None)
    apply_track_defaults(args, "libero_pro")
    assert args.backbone == "starvla_qwen_oft" and "Qwen3-VL-OFT-LIBERO-4in1" in str(args.checkpoint)
    emb = load_embodiment_config("franka_libero")
    assert emb.default_backbone_key == "starvla_qwen_oft"
    for key in ("starvla_qwen_oft", "starvla_qwen_pi", "starvla_qwen_pi_libero_plus"):
        b = emb.get_backbone_binding(key)
        assert b.rolling_noise == (b.family == "StarVLA-QwenPI")


def test_libero_checkout_isolation(tmp_path, monkeypatch) -> None:
    import os
    import sys

    from benchmarks.common.libero_protocol import isolate_libero_checkout

    root = tmp_path / "LIBERO-plus"
    (root / "libero" / "libero").mkdir(parents=True)
    cfg = tmp_path / "cfg_plus"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    info = isolate_libero_checkout("libero_plus", libero_root=root, config_path=cfg)
    assert sys.path[0] == str(root.resolve()) and os.environ["PYTHONPATH"].split(os.pathsep)[0] == str(root.resolve())
    assert os.environ["LIBERO_CONFIG_PATH"] == str(cfg) and info["libero_config_path"] == str(cfg)
    text = (cfg / "config.yaml").read_text()
    assert str(root.resolve() / "libero" / "libero" / "bddl_files") in text


def test_core_rolling_noise_scope_is_deterministic_and_restores_rng() -> None:
    from fermata.core.rolling_noise import derive_rolling_seed, rolling_noise_scope

    assert derive_rolling_seed("ep", 0, 3) == derive_rolling_seed("ep", 0, 3) != derive_rolling_seed("ep", 0, 4)
    before = torch.get_rng_state().clone()
    with rolling_noise_scope("ep", 0, 3, devices=[]):
        a = torch.randn(4, 7)
    with rolling_noise_scope("ep", 0, 3, devices=[]):
        b = torch.randn(4, 7)
    assert torch.equal(a, b) and torch.equal(torch.get_rng_state(), before)


# --------------------------------------------------------------------------------------------
# Regression: LIBERO action / observation contract must match the official StarVLA LIBERO client.
# --------------------------------------------------------------------------------------------
def test_policy_chunk_to_env_matches_official_starvla_client() -> None:
    from benchmarks.common.libero_mujoco import policy_chunk_to_env

    chunk = np.zeros((16, 7), dtype=np.float32)
    chunk[:, 0] = np.arange(16)
    chunk[:, 6] = np.r_[np.ones(4), np.zeros(4), np.full(8, 0.7)]  # open_gripper in [0, 1], 1 = open
    before = chunk.copy()
    env = policy_chunk_to_env(chunk, execute_horizon=8)
    assert env.shape == (8, 7)
    assert np.array_equal(env[:, 0], np.arange(8))
    assert np.array_equal(env[:4, 6], -np.ones(4))  # open  -> -1
    assert np.array_equal(env[4:8, 6], np.ones(4))  # close -> +1
    assert np.array_equal(chunk, before), "input must not be mutated"
    assert policy_chunk_to_env(chunk).shape == (16, 7)
    with pytest.raises(ValueError):
        policy_chunk_to_env(np.zeros((8, 14)))


def test_unnorm_key_resolution() -> None:
    from fermata.runtime import resolve_unnorm_key

    assert resolve_unnorm_key("franka", ["franka", "aloha"]) == "franka"
    assert resolve_unnorm_key("franka", ["libero_4in1"]) == "libero_4in1"  # single key: official auto-pick
    assert resolve_unnorm_key("franka", []) == "franka"
    with pytest.raises(ValueError):
        resolve_unnorm_key("franka", ["a", "b"])


def test_franka_bindings_follow_official_libero_inputs() -> None:
    emb = load_embodiment_config("franka_libero")
    for key in ("starvla_qwen_oft", "starvla_qwen_pi", "starvla_qwen_pi_libero_plus"):
        b = emb.get_backbone_binding(key)
        assert b.image_size == (224, 224) and b.pass_state is False
    rt = load_embodiment_config("aloha_robotwin").get_backbone_binding()
    assert rt.image_size is None and rt.pass_state is True  # RoboTwin path unchanged


def test_libero_protocol_splits_and_seed_defaults() -> None:
    from benchmarks.common import cli
    from benchmarks.common.libero_protocol import apply_split
    from benchmarks.libero_plus.adapter import add_args as plus_args
    from benchmarks.libero_pro.adapter import add_args as pro_args

    p = cli.base_parser("pro")
    pro_args(p)
    a = p.parse_args(["--output", "o"])
    apply_split(a, "libero_pro")
    assert a.seed == 7 and a.init_states == "0:10"  # no flags -> official blind eval split
    for split, rng in (("eval", "0:10"), ("dev", "10:15"), ("train", "15:50")):
        a = p.parse_args(["--output", "o", "--split", split])
        apply_split(a, "libero_pro")
        assert a.init_states == rng and a.seed == 7
    assert set(cli.parse_range("15:50")).isdisjoint(cli.parse_range("0:10") + cli.parse_range("10:15"))
    with pytest.raises(ValueError):
        a = p.parse_args(["--output", "o", "--split", "eval", "--init-states", "0:50"])
        apply_split(a, "libero_pro")

    q = cli.base_parser("plus")
    plus_args(q)
    a = q.parse_args(["--output", "o", "--split", "eval"])
    apply_split(a, "libero_plus")
    assert a.init_states == "0" and a.seed == 7  # official: init index 0, one trial, seed 7
    a = q.parse_args(["--output", "o", "--split", "train"])
    apply_split(a, "libero_plus")
    assert a.seed >= 100 and 0 not in cli.parse_range(a.init_states)


def test_libero_config_is_rewritten_when_root_changes(tmp_path) -> None:
    import yaml

    from benchmarks.common.libero_protocol import write_libero_config

    cfg = write_libero_config(tmp_path / "cfg", tmp_path / "A")
    assert yaml.safe_load(cfg.read_text())["benchmark_root"].startswith(str(tmp_path / "A"))
    cfg = write_libero_config(tmp_path / "cfg", tmp_path / "B")
    assert yaml.safe_load(cfg.read_text())["benchmark_root"].startswith(str(tmp_path / "B"))
    assert not list((tmp_path / "cfg").glob(".config.yaml.*.tmp"))
