"""Unified Code LoRA Trainer: Counterfactual-Retry-Filtered SFT + Zero Task_Name Adaptive Cutpoint GRPO.

Locked identical hyperparameters from `configs/default_hyperparams.yaml`:
  - Counterfactual retry filter: retains only verified net-positive recovery turns (R_branch > R_s1_continue)
  - Zero task_name informativeness-adaptive cutpoint scheduler: automatically skips G/G all-solved cutpoints,
    focuses partial-solve (0 < p_hat < 1) & non-zero-variance stalled cutpoints
  - Fixed beta_kl = 0.02 unbiased token-level KL anchor to prevent tool collapse
  - Unified turn-balanced episode weight (M_bar / M_i) so long rambling rollouts never dominate short recoveries
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rua_unified.embodiment import load_shared_hyperparams


def filter_counterfactual_sft_samples(samples: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter rendered samples to verified counterfactual recovery winners (non-rejected, net-positive gain)."""
    kept: list[dict[str, Any]] = []
    dropped_rejected = 0
    dropped_no_gain = 0
    for s in samples:
        if bool(s.get("round_rejected", False)):
            dropped_rejected += 1
            continue
        if float(s.get("counterfactual_gain", 0.0)) <= 0.0:
            dropped_no_gain += 1
            continue
        kept.append(s)

    # Recompute unified turn-balanced weights M_bar / M_i across retained episodes
    if kept:
        ep_turns: dict[str, int] = {}
        for s in kept:
            ep = str(s["episode_id"])
            ep_turns[ep] = ep_turns.get(ep, 0) + 1
        m_bar = float(np.mean(list(ep_turns.values())))
        for s in kept:
            m_i = max(1, ep_turns[str(s["episode_id"])])
            s["turn_balance_weight"] = round(float(m_bar / m_i), 6)

    stats = {
        "input_samples": len(samples),
        "kept_samples": len(kept),
        "dropped_rejected": dropped_rejected,
        "dropped_non_positive_counterfactual": dropped_no_gain,
    }
    return kept, stats


@dataclass
class CutpointGroupStats:
    cutpoint_id: str
    group_size: int
    solve_rate: float
    progress_std: float
    informativeness_weight: float
    skipped_all_solved: bool


class AdaptiveCutpointGRPOScheduler:
    """Zero task_name informativeness-adaptive cutpoint scheduler for Multi-Turn Cutpoint GRPO."""

    def __init__(self, hyperparams: dict[str, Any] | None = None) -> None:
        hp = (hyperparams or load_shared_hyperparams())["grpo"]
        self.group_size = int(hp["group_size"])
        self.beta_kl = float(hp["beta_kl"])
        self.clip_eps = float(hp["clip_eps"])
        self.skip_all_solved_threshold = float(hp["skip_all_solved_threshold"])
        self.stalled_variance_bonus = float(hp["stalled_variance_bonus"])
        self.turn_balance_norm = bool(hp["turn_balance_norm"])

    def score_cutpoint_groups(self, rollouts_by_cutpoint: dict[str, list[dict[str, Any]]]) -> list[CutpointGroupStats]:
        """Score cutpoints purely from group solve rate & progress variance (ZERO task_name inspection)."""
        out: list[CutpointGroupStats] = []
        for cid, group in sorted(rollouts_by_cutpoint.items()):
            g_n = len(group)
            if g_n == 0:
                continue
            succs = np.asarray([1.0 if bool(r.get("success")) else 0.0 for r in group], dtype=np.float64)
            progs = np.asarray([float(r.get("progress_score", s)) for r, s in zip(group, succs)], dtype=np.float64)
            p_hat = float(succs.mean())
            p_std = float(progs.std())
            # Automatically skip G/G all-solved cutpoints (zero policy gradient signal!)
            if p_hat >= self.skip_all_solved_threshold - 1e-9:
                out.append(
                    CutpointGroupStats(
                        cutpoint_id=cid,
                        group_size=g_n,
                        solve_rate=round(p_hat, 4),
                        progress_std=round(p_std, 4),
                        informativeness_weight=0.0,
                        skipped_all_solved=True,
                    )
                )
                continue
            # Partial-solve cutpoints peak at p_hat=0.5 (sqrt(p*(1-p))); stalled cutpoints retain bonus when progress varies
            info_w = float(np.sqrt(max(0.0, p_hat * (1.0 - p_hat))))
            if p_hat <= 1e-9 and p_std > 1e-6:
                info_w += self.stalled_variance_bonus * min(1.0, p_std)
            out.append(
                CutpointGroupStats(
                    cutpoint_id=cid,
                    group_size=g_n,
                    solve_rate=round(p_hat, 4),
                    progress_std=round(p_std, 4),
                    informativeness_weight=round(info_w, 6),
                    skipped_all_solved=False,
                )
            )
        return out

    def compute_group_advantages_and_weights(
        self,
        rollouts_by_cutpoint: dict[str, list[dict[str, Any]]],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Compute group-normalized GRPO advantages + turn-balanced weights (M_bar / M_i) skipping all-solved cutpoints."""
        stats = self.score_cutpoint_groups(rollouts_by_cutpoint)
        active_episodes: list[dict[str, Any]] = []
        skipped_groups = 0

        for st in stats:
            if st.skipped_all_solved or st.informativeness_weight <= 0.0:
                skipped_groups += 1
                continue
            group = rollouts_by_cutpoint[st.cutpoint_id]
            rewards = np.asarray([float(r["reward"]) for r in group], dtype=np.float64)
            r_std = float(rewards.std())
            if r_std < 1e-8:
                skipped_groups += 1
                continue
            advs = (rewards - float(rewards.mean())) / (r_std + 1e-6)
            for r, adv in zip(group, advs):
                active_episodes.append(
                    {
                        **r,
                        "cutpoint_id": st.cutpoint_id,
                        "advantage": float(adv),
                        "info_weight": float(st.informativeness_weight),
                        "num_turns": max(1, int(r.get("num_turns", 1))),
                    }
                )

        if active_episodes:
            m_bar = float(np.mean([e["num_turns"] for e in active_episodes]))
            for e in active_episodes:
                tb = (m_bar / float(e["num_turns"])) if self.turn_balance_norm else 1.0
                e["turn_balance_weight"] = float(tb)
                e["effective_weight"] = float(e["info_weight"] * tb)
        else:
            m_bar = 0.0

        summary = {
            "total_cutpoints": len(stats),
            "skipped_cutpoints": skipped_groups,
            "active_episodes": len(active_episodes),
            "mean_turns_m_bar": round(m_bar, 3),
            "beta_kl": self.beta_kl,
        }
        return active_episodes, summary


def compute_turn_balanced_grpo_loss(
    policy_logprobs: Any,
    old_logprobs: Any,
    ref_logprobs: Any,
    advantages: Any,
    turn_counts: Any,
    *,
    beta_kl: float = 0.02,
    clip_eps: float = 0.20,
    info_weights: Any | None = None,
) -> tuple[Any, dict[str, float]]:
    """Differentiable PyTorch GRPO objective with fixed beta_kl=0.02 and turn-balanced weight (M_bar / M_i)."""
    import torch

    ratio = torch.exp(torch.clamp(policy_logprobs - old_logprobs, -20.0, 20.0))
    clipped = torch.clamp(ratio, 1.0 - float(clip_eps), 1.0 + float(clip_eps))
    pg_loss = -torch.minimum(ratio * advantages, clipped * advantages)

    # Unbiased Schulman KL approximation: exp(ref - pi) - (ref - pi) - 1 >= 0
    log_diff = torch.clamp(ref_logprobs - policy_logprobs, -20.0, 20.0)
    kl_term = torch.exp(log_diff) - log_diff - 1.0

    m_i = turn_counts.float().clamp(min=1.0)
    m_bar = m_i.mean()
    tb_w = m_bar / m_i
    weights = tb_w if info_weights is None else (tb_w * info_weights.float())
    weights = weights / weights.mean().clamp(min=1e-6)

    total_loss = (weights * (pg_loss + float(beta_kl) * kl_term)).mean()
    metrics = {
        "loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().mean().item()),
        "mean_kl": float(kl_term.detach().mean().item()),
        "beta_kl": float(beta_kl),
        "m_bar": float(m_bar.detach().item()),
    }
    return total_loss, metrics
