"""Pure-CPU Unit Tests: Read-Only Vault Ingestor, Blind Unseen Test Slice, GRPO & Contact LoRA Slicer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from rua_unified.core.data_renderer import (
    ReadOnlyVaultIngestor,
    ZeroLeakageBlacklist,
    select_unseen_robotwin_test_slice,
)
from rua_unified.paths import data_dir
from rua_unified.core.tools import CANONICAL_TOOLS
from rua_unified.core.trainer_code_lora import (
    AdaptiveCutpointGRPOScheduler,
    compute_turn_balanced_grpo_loss,
    filter_counterfactual_sft_samples,
)
from rua_unified.core.trainer_contact_lora import extract_proprioceptive_contact_segments
from rua_unified.embodiment import load_embodiment_config


def _write_mock_branch(
    root: Path,
    name: str,
    *,
    seed: int,
    success: bool,
    s1_success: bool = False,
    layout_sha: str | None = None,
    init_state: int | None = None,
    cam_name: str = "head_camera",
) -> Path:
    bdir = root / name
    (bdir / "round_000").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((48, 48, 3), 100, dtype=np.uint8)).save(bdir / "round_000" / f"{cam_name}.png")
    res: dict[str, object] = {
        "seed": seed,
        "instruction": "align object cleanly",
        "official_success": success,
        "source_s1_success": s1_success,
    }
    if layout_sha is not None:
        res["layout_sha256"] = layout_sha
    if init_state is not None:
        res["init_state"] = init_state
    (bdir / "result.json").write_text(json.dumps(res), encoding="utf-8")
    rounds = [
        {
            "round": 0,
            "parse_ok": True,
            "reasoning": "Press object gently then handoff.",
            "memory_note": "step 0",
            "robot_before": {"left_gripper_norm": 1.0, "right_gripper_norm": 1.0},
            "calls": [
                {"tool": "press_3d", "arm": "right", "xyz_mm": [10.0, 0.0, 800.0], "press_depth_mm": 12.0},
                {"tool": "return_act", "handoff_mode": "pregrasp_stage", "burst_steps": 50},
            ],
            "receipts": [{"status": "ok"}, {"status": "ok"}],
        }
    ]
    (bdir / "rounds.json").write_text(json.dumps(rounds), encoding="utf-8")
    return bdir


def test_readonly_vault_ingestor_zero_leakage_and_canonicalization(tmp_path: Path) -> None:
    aloha = load_embodiment_config("aloha_robotwin")
    _write_mock_branch(tmp_path, "b_good", seed=250, success=True, s1_success=False)
    _write_mock_branch(tmp_path, "b_leaked_seed", seed=3, success=True)
    _write_mock_branch(tmp_path, "b_leaked_sha", seed=300, success=True, layout_sha="deadbeef")
    _write_mock_branch(tmp_path, "b_no_gain", seed=301, success=True, s1_success=True)

    bl = ZeroLeakageBlacklist(forbidden_seeds=frozenset({3}), forbidden_layout_sha256=frozenset({"deadbeef"}), min_train_seed=100)
    ing = ReadOnlyVaultIngestor(aloha, blacklist=bl)
    samples, stats = ing.ingest_vault_branches_dir(tmp_path)
    assert stats["branches_scanned"] == 4
    assert stats["leaked_rejected"] == 2
    assert stats["branches_ok"] == 2
    assert all(t in CANONICAL_TOOLS for s in samples for t in s["target_tools"])

    kept, fstats = filter_counterfactual_sft_samples(samples)
    assert fstats["kept_samples"] == 1
    assert kept[0]["episode_id"] == "b_good"
    assert kept[0]["turn_balance_weight"] == 1.0


def test_synthetic_unseen_robotwin_test_slice_seeds_10_to_19(tmp_path: Path) -> None:
    # Build synthetic 100-cell x 25-seed protocol to verify deterministic blind slice extraction on any host
    test_cases = []
    for t_idx in range(50):
        for s_name in ("demo_clean", "demo_randomized"):
            base = t_idx * 1000 + (0 if s_name == "demo_clean" else 500)
            for r in range(25):
                test_cases.append({"task": f"synthetic_t{t_idx:02d}", "setting": s_name, "seed": 200000 + base + r})
    p_test = tmp_path / "test_v2_10k.json"
    p_dev = tmp_path / "dev_v2.json"
    p_train = tmp_path / "train_v2.json"
    p_test.write_text(json.dumps({"cases": test_cases}), encoding="utf-8")
    p_dev.write_text(json.dumps({"cases": [{"task": "synthetic_t00", "setting": "demo_clean", "seed": 100}]}), encoding="utf-8")
    p_train.write_text(json.dumps({"cases": [{"task": "synthetic_t00", "setting": "demo_clean", "seed": 1}]}), encoding="utf-8")

    cases, audit = select_unseen_robotwin_test_slice(
        p_test,
        seed_rank_start=10,
        seed_rank_end=20,
        dev_protocol_path=p_dev,
        train_protocol_path=p_train,
    )
    assert len(cases) == 1000
    assert audit["unique_cells"] == 100
    assert audit["train_dev_overlap"] == 0
    assert audit["prior_test_slice_overlap"] == 0


def test_real_readonly_robotwin_unseen_test_slice_when_present() -> None:
    p_test = data_dir() / "protocols" / "test_v2_10k.json"
    if not p_test.is_file():
        pytest.skip("Frozen test_v2_10k.json not present in DATA_DIR/protocols")
    cases, audit = select_unseen_robotwin_test_slice(seed_rank_start=10, seed_rank_end=20)
    assert len(cases) == 1000
    assert audit["unique_cells"] == 100
    assert audit["train_dev_overlap"] == 0
    assert audit["prior_test_slice_overlap"] == 0


def test_adaptive_grpo_skips_all_solved_and_computes_turn_balanced_kl_loss() -> None:
    sched = AdaptiveCutpointGRPOScheduler()
    rollouts = {
        "cp_all_solved": [{"success": True, "reward": 1.0, "num_turns": 2} for _ in range(4)],
        "cp_partial": [
            {"success": True, "reward": 1.0, "num_turns": 2},
            {"success": True, "reward": 1.0, "num_turns": 4},
            {"success": False, "reward": 0.0, "num_turns": 8},
            {"success": False, "reward": 0.0, "num_turns": 6},
        ],
        "cp_stalled_with_progress_var": [
            {"success": False, "reward": 0.4, "progress_score": 0.4, "num_turns": 3},
            {"success": False, "reward": 0.1, "progress_score": 0.1, "num_turns": 5},
            {"success": False, "reward": 0.0, "progress_score": 0.0, "num_turns": 5},
            {"success": False, "reward": 0.2, "progress_score": 0.2, "num_turns": 3},
        ],
    }
    eps, summ = sched.compute_group_advantages_and_weights(rollouts)
    assert summ["skipped_cutpoints"] == 1
    assert summ["active_episodes"] == 8
    assert all(e["cutpoint_id"] != "cp_all_solved" for e in eps)

    # Shorter episodes receive higher turn-balance weight (M_bar / M_i)
    w_short = [e["turn_balance_weight"] for e in eps if e["num_turns"] == 2][0]
    w_long = [e["turn_balance_weight"] for e in eps if e["num_turns"] == 8][0]
    assert w_short > w_long

    pi = torch.tensor([-1.1, -1.5, -0.9, -2.0], requires_grad=True)
    old = torch.tensor([-1.0, -1.6, -0.8, -2.1])
    ref = torch.tensor([-1.0, -1.4, -0.85, -1.9])
    adv = torch.tensor([1.0, -1.0, 0.8, -0.8])
    turns = torch.tensor([2.0, 8.0, 3.0, 6.0])
    loss, m = compute_turn_balanced_grpo_loss(pi, old, ref, adv, turns, beta_kl=0.02)
    loss.backward()
    assert pi.grad is not None and torch.isfinite(pi.grad).all()
    assert m["mean_kl"] >= 0.0 and m["beta_kl"] == 0.02


def test_proprioceptive_contact_lora_slicer_bimanual_and_single_arm() -> None:
    aloha = load_embodiment_config("aloha_robotwin")
    q_bi = np.zeros((100, 14), dtype=np.float32)
    q_bi[:, 6] = 0.045    # physical raw open (m)
    q_bi[:, 13] = 0.045
    q_bi[35:, 6] = 0.010  # left arm sharp closing contact at step 35
    q_bi[70:, 13] = 0.005 # right arm sharp closing contact at step 70
    segs_bi = extract_proprioceptive_contact_segments(q_bi, aloha)
    assert len(segs_bi) == 2
    assert segs_bi[0].arm == "left" and segs_bi[0].contact_step == 35 and segs_bi[0].transition_kind == "closing_contact"
    assert segs_bi[1].arm == "right" and segs_bi[1].contact_step == 70

    franka = load_embodiment_config("franka_libero")
    q_one = np.zeros((80, 8), dtype=np.float32)
    q_one[:, 7] = 0.08   # raw open (m)
    q_one[40:, 7] = 0.0  # raw close at step 40
    segs_one = extract_proprioceptive_contact_segments(q_one, franka)
    assert len(segs_one) == 1 and segs_one[0].arm == "single" and segs_one[0].contact_step == 40
