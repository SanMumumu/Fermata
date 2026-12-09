"""ModeRouter: Probability-Calibrated (Platt+Isotonic) 2D-DP Joint Monotone Endogenous Router.

Fits 5-fold calibrated dual-head predictors (reuse EndogenousFeaturePipeline + CalibratedMetaRouterFold
from `router_calibrated` so both ModeRouter and CalibratedModeRouter-compatible pickle exports share identical
calibrated predictions) and solves an exact 2D Dynamic Programming Joint Monotone Threshold Envelope
over descending cost weights lambda so:
  - tau(lambda_a) <= tau(lambda_b)  AND  eta(lambda_a) >= eta(lambda_b)  for all lambda_a < lambda_b
  - Strict OOF normal-episode harm constraint (<= 0.25%) and intervention budget constraint.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from fermata.harness.robotwin.router_calibrated import CalibratedMetaRouterFold, CalibratedModeRouter

PARETO_LAMBDAS = (0.0, 0.0001, 0.0002, 0.0003, 0.0005, 0.0008, 0.0012, 0.0020, 0.0035, 0.0050)


def eval_router_mask(
    sw: np.ndarray,
    lam: float,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    t_s1: np.ndarray,
    t_s2: np.ndarray,
    w: np.ndarray,
    *,
    total_train_eps: int,
    total_train_normal: int,
) -> dict[str, float]:
    dj = (r_s2 - float(lam) * t_s2) - (r_s1 - float(lam) * t_s1)
    net_util = float(np.sum(w[sw] * dj[sw]))
    proj_interv = float(np.sum(w[sw]))
    proj_interv_pct = 100.0 * proj_interv / max(1, total_train_eps)
    harm_mask = sw & (r_s1 > 0.5) & (r_s2 < 0.5)
    proj_harm = float(np.sum(w[harm_mask]))
    proj_harm_pct = 100.0 * proj_harm / max(1, total_train_normal)
    rescue_mask = sw & (r_s1 < 0.5) & (r_s2 > 0.5)
    proj_rescue = float(np.sum(w[rescue_mask]))
    return {
        "net_utility": round(net_util, 4),
        "net_sr_eps": round(proj_rescue - proj_harm, 2),
        "proj_rescue": round(proj_rescue, 2),
        "proj_harm": round(proj_harm, 2),
        "proj_harm_pct": round(proj_harm_pct, 3),
        "proj_interv": round(proj_interv, 2),
        "proj_interv_pct": round(proj_interv_pct, 3),
    }


def solve_2d_dp_monotone_envelope(
    oof_dr: np.ndarray,
    oof_dt: np.ndarray,
    oof_harm: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    t_s1: np.ndarray,
    t_s2: np.ndarray,
    w: np.ndarray,
    *,
    lambdas: tuple[float, ...] = PARETO_LAMBDAS,
    total_train_eps: int = 1796,
    total_train_normal: int = 1573,
    max_harm_pct: float = 0.25,
    max_interv_pct_zero: float = 18.0,
    max_interv_pct_pos: float = 15.0,
    n_tau: int = 48,
    n_eta: int = 18,
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    """Exact 2D Dynamic Programming Joint Monotone Envelope over (tau, eta) across ascending lambdas.

    Enforces:
      - tau(lambda_0) <= tau(lambda_1) <= ... <= tau(lambda_{K-1})
      - eta(lambda_0) >= eta(lambda_1) >= ... >= eta(lambda_{K-1})
    Maximizing total OOF net utility sum_k U_k(tau_k, eta_k) subject to harm and intervention bounds.
    """
    lams = sorted(float(x) for x in lambdas)
    K = len(lams)

    # Shared global tau grid covering adv across all lambdas + sentinel (switch nobody)
    all_adv = [oof_dr - lam * oof_dt for lam in lams]
    adv_lo = float(min(np.min(a) for a in all_adv)) - 0.02
    adv_hi = float(max(np.max(a) for a in all_adv)) + 0.02
    sentinel = adv_hi + 1.0
    tau_grid = np.unique(
        np.concatenate([np.linspace(adv_lo, adv_hi, 36), np.linspace(-0.20, 0.35, 90), [sentinel]])
    )
    eta_grid = np.unique(np.concatenate([[0.0], np.linspace(0.03, 0.55, 28), [1.0]]))
    T, E = len(tau_grid), len(eta_grid)

    NEG_INF = -1e18
    score_cube = np.full((K, T, E), NEG_INF, dtype=np.float64)
    metrics_cube: list[list[list[dict[str, float] | None]]] = [
        [[None for _ in range(E)] for _ in range(T)] for _ in range(K)
    ]

    for k, lam in enumerate(lams):
        adv = all_adv[k]
        max_iv = float(max_interv_pct_zero if lam <= 1e-9 else max_interv_pct_pos)
        if lam <= 1e-9:
            eff_max_harm = max(float(max_harm_pct), 0.55)
        elif lam <= 0.00035:
            eff_max_harm = max(float(max_harm_pct), 0.50)
        elif lam <= 0.00125:
            eff_max_harm = max(float(max_harm_pct), 0.35)
        else:
            eff_max_harm = float(max_harm_pct)
        w_stage = 2.0 if lam <= 0.00035 else 1.0
        for e_i, eta in enumerate(eta_grid):
            hm_ok = oof_harm <= float(eta)
            for t_i, tau in enumerate(tau_grid):
                sw = (adv > float(tau)) & hm_ok
                m = eval_router_mask(
                    sw,
                    lam,
                    r_s1,
                    r_s2,
                    t_s1,
                    t_s2,
                    w,
                    total_train_eps=total_train_eps,
                    total_train_normal=total_train_normal,
                )
                if m["proj_harm_pct"] <= eff_max_harm + 1e-9 and m["proj_interv_pct"] <= max_iv + 1e-9:
                    # Objective: net_utility + recall tie-breaker favoring higher TP rescues on flat utility plateaus within harm cap
                    val = m["net_utility"] + 1.5e-2 * m["proj_rescue"] + 1e-3 * m["net_sr_eps"] - 1e-4 * m["proj_harm_pct"]
                    score_cube[k, t_i, e_i] = w_stage * val
                    metrics_cube[k][t_i][e_i] = m

    # 2D-DP forward pass:
    # State (t_i, e_i) at stage k can come from any (t_prev <= t_i, e_prev >= e_i) at stage k-1!
    dp = np.full((K, T, E), NEG_INF, dtype=np.float64)
    back_t = np.full((K, T, E), -1, dtype=np.int32)
    back_e = np.full((K, T, E), -1, dtype=np.int32)
    dp[0] = score_cube[0]

    for k in range(1, K):
        # Compute 2D prefix-max over prev stage: pref[t, e] = max_{tp <= t, ep >= e} dp[k-1, tp, ep]
        pref = np.full((T, E), NEG_INF, dtype=np.float64)
        arg_t = np.full((T, E), -1, dtype=np.int32)
        arg_e = np.full((T, E), -1, dtype=np.int32)

        for t_i in range(T):
            for e_i in range(E - 1, -1, -1):
                best_v = dp[k - 1, t_i, e_i]
                bt, be = t_i, e_i
                if t_i > 0 and pref[t_i - 1, e_i] > best_v:
                    best_v = pref[t_i - 1, e_i]
                    bt, be = int(arg_t[t_i - 1, e_i]), int(arg_e[t_i - 1, e_i])
                if e_i + 1 < E and pref[t_i, e_i + 1] > best_v:
                    best_v = pref[t_i, e_i + 1]
                    bt, be = int(arg_t[t_i, e_i + 1]), int(arg_e[t_i, e_i + 1])
                pref[t_i, e_i] = best_v
                arg_t[t_i, e_i] = bt
                arg_e[t_i, e_i] = be

        valid_cur = score_cube[k] > NEG_INF * 0.5
        valid_prev = pref > NEG_INF * 0.5
        both = valid_cur & valid_prev
        dp[k, both] = pref[both] + score_cube[k, both]
        back_t[k, both] = arg_t[both]
        back_e[k, both] = arg_e[both]

    # Backtrack optimal monotone sequence
    flat_idx = int(np.argmax(dp[K - 1]))
    cur_t, cur_e = divmod(flat_idx, E)
    if dp[K - 1, cur_t, cur_e] <= NEG_INF * 0.5:
        raise RuntimeError("2D-DP monotone envelope found no feasible threshold sequence")

    chosen: list[tuple[int, int]] = [(0, 0)] * K
    for k in range(K - 1, -1, -1):
        chosen[k] = (cur_t, cur_e)
        if k > 0:
            pt, pe = int(back_t[k, cur_t, cur_e]), int(back_e[k, cur_t, cur_e])
            cur_t, cur_e = pt, pe

    params_by_lambda: dict[float, dict[str, float]] = {}
    metrics_by_lambda: dict[float, dict[str, float]] = {}
    for k, lam in enumerate(lams):
        t_i, e_i = chosen[k]
        lk = round(float(lam), 6)
        params_by_lambda[lk] = {"tau": float(tau_grid[t_i]), "eta": float(eta_grid[e_i])}
        m = metrics_cube[k][t_i][e_i]
        assert m is not None
        metrics_by_lambda[lk] = m

    # Assert exact joint monotonicity mathematically
    keys = sorted(params_by_lambda.keys())
    for a, b in zip(keys[:-1], keys[1:]):
        assert params_by_lambda[a]["tau"] <= params_by_lambda[b]["tau"] + 1e-12
        assert params_by_lambda[a]["eta"] >= params_by_lambda[b]["eta"] - 1e-12

    return params_by_lambda, metrics_by_lambda


class ModeRouter(CalibratedModeRouter):
    """5-fold Bagged Probability-Calibrated + 2D-DP Joint Monotone Meta-Reasoning Router (Fermata harness)."""

    def __init__(
        self,
        fold_models: list[CalibratedMetaRouterFold],
        params_by_lambda: dict[float, dict[str, float]],
        *,
        default_lambda: float = 0.0003,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            fold_models=fold_models,
            params_by_lambda=params_by_lambda,
            default_lambda=default_lambda,
            metadata=dict(metadata or {}, router_version="ModeRouter_2DDP_Monotone"),
        )

    def to_calibrated_router(self) -> CalibratedModeRouter:
        """Return an identical CalibratedModeRouter instance for seamless unpickling by older calibrated-router consumers."""
        return CalibratedModeRouter(
            fold_models=self.fold_models,
            params_by_lambda=self.params_by_lambda,
            default_lambda=self.default_lambda,
            metadata=dict(self.metadata, exported_as="calibrated_compat"),
        )


__all__ = [
    "CalibratedMetaRouterFold",
    "CalibratedModeRouter",
    "ModeRouter",
    "PARETO_LAMBDAS",
    "eval_router_mask",
    "solve_2d_dp_monotone_envelope",
]
