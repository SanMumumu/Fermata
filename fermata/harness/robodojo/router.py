"""Dual-Entry Endogenous Monotone Router (`ModeRouterDojo`): Turn-0 Cognitive Gate + Mid-Episode Stall Gate.

Zero task name inputs or branching anywhere:
- **Entry 1 (`Turn-0`, step=0)**: Consumes ONLY frozen `WALL-OSS` (`disable_adapter()`) `h_0` (`h_first`, `h_mean`,
  `h_std_norm`) + 6D multi-sample flow dispersion (`flow_disp_6`, K=3 blake2b seeds) + 8D initial chunk kinematics
  (`chunk_8`) + 14D `qpos_0`. Detects cognitive / open-vocabulary / zero-baseline episodes BEFORE System 1 grasps
  the wrong object!
- **Entry 2 (`Mid-Episode`, stall trigger)**: Consumes frozen `WALL-OSS` (`h_first`, `h_mean`, `h_std_norm`) +
  19D normalized kinematics (`kin_19`) + 3D trigger reason (`trig_3`) + 8D EE chunk kinematics (`chunk_8`) +
  3D `URDFSphereFK`-masked external scene motion (`ext_motion_3`).
- **Joint 2D-DP Monotone Pareto Envelope**:
  Calibrates ordered thresholds `tau(lam_0) <= ... <= tau(lam_{M-1})` and `eta(lam_0) >= ... >= eta(lam_{M-1})`
  across 10 Pareto lambdas via 5-fold Platt (0.55) + Isotonic (0.45) out-of-fold predictions, strictly enforcing
  OOF normal harm `<= 0.25%`!
- **3090 Golden Cache Compatibility**:
  Episodes where NEITHER Turn-0 NOR Mid-Episode triggers are 100% pure WALL-OSS (`Gate 0 == 0.0`) and reuse
  the frozen `2,100 / 2,100` S1 cache directly; Turn-0 triggered episodes launch Stage 2 at `cut_step=0`
  with `0.0s` prefix replay!
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

DEFAULT_PARETO_LAMBDAS: tuple[float, ...] = (
    0.0,
    0.0001,
    0.0002,
    0.0003,
    0.0005,
    0.001,
    0.002,
    0.003,
    0.005,
    0.01,
)


def _fit_platt_isotonic(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_c: float, seed: int) -> dict[str, Any]:
    pos = int(np.sum(y > 0))
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return {"const": float(pos / max(1, len(y)))}
    cv_k = min(3, pos, neg)
    if cv_k < 2:
        lr = LogisticRegression(C=reg_c, max_iter=1000, random_state=seed)
        lr.fit(X, y, sample_weight=w)
        return {"raw": lr}
    platt = CalibratedClassifierCV(LogisticRegression(C=reg_c, max_iter=1000, random_state=seed), method="sigmoid", cv=cv_k)
    iso = CalibratedClassifierCV(LogisticRegression(C=reg_c, max_iter=1000, random_state=seed), method="isotonic", cv=cv_k)
    platt.fit(X, y, sample_weight=w)
    iso.fit(X, y, sample_weight=w)
    return {"platt": platt, "iso": iso}


def _predict_platt_isotonic(bundle: dict[str, Any], X: np.ndarray, platt_w: float = 0.55, iso_w: float = 0.45) -> np.ndarray:
    if "const" in bundle:
        return np.full(len(X), bundle["const"], dtype=np.float64)
    if "raw" in bundle:
        return bundle["raw"].predict_proba(X)[:, 1].astype(np.float64)
    p1 = bundle["platt"].predict_proba(X)[:, 1].astype(np.float64)
    p2 = bundle["iso"].predict_proba(X)[:, 1].astype(np.float64)
    return float(platt_w) * p1 + float(iso_w) * p2


class _BranchFeaturePipe:
    """PCA over frozen VLM hidden states + weighted StandardScaler over physical auxiliary vector."""

    def __init__(self, *, pca_dim: int = 16, aux_weight: float = 0.35, seed: int = 42) -> None:
        self.pca_dim = int(pca_dim)
        self.aux_weight = float(aux_weight)
        self.seed = int(seed)
        self.h_scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.aux_scaler: StandardScaler | None = None

    def fit_transform(self, h_first: np.ndarray, h_mean: np.ndarray, aux: np.ndarray) -> np.ndarray:
        aux_arr = np.nan_to_num(np.asarray(aux, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        self.aux_scaler = StandardScaler()
        aux_z = self.aux_scaler.fit_transform(aux_arr) * self.aux_weight

        h_cat = np.concatenate(
            [
                np.nan_to_num(np.asarray(h_first, dtype=np.float32), nan=0.0),
                np.nan_to_num(np.asarray(h_mean, dtype=np.float32), nan=0.0),
            ],
            axis=1,
        )
        self.h_scaler = StandardScaler()
        h_z = self.h_scaler.fit_transform(h_cat)
        n_comp = max(1, min(self.pca_dim, h_z.shape[0] - 1, h_z.shape[1]))
        self.pca = PCA(n_components=n_comp, random_state=self.seed)
        h_p = self.pca.fit_transform(h_z)
        return np.concatenate([h_p, aux_z], axis=1).astype(np.float32)

    def transform(self, h_first: np.ndarray, h_mean: np.ndarray, aux: np.ndarray) -> np.ndarray:
        assert self.aux_scaler is not None and self.h_scaler is not None and self.pca is not None
        aux_arr = np.nan_to_num(np.asarray(aux, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        aux_z = self.aux_scaler.transform(aux_arr) * getattr(self, "aux_weight", 1.0)
        h_cat = np.concatenate(
            [
                np.nan_to_num(np.asarray(h_first, dtype=np.float32), nan=0.0),
                np.nan_to_num(np.asarray(h_mean, dtype=np.float32), nan=0.0),
            ],
            axis=1,
        )
        h_p = self.pca.transform(self.h_scaler.transform(h_cat))
        return np.concatenate([h_p, aux_z], axis=1).astype(np.float32)


class _CalibratedBranchModel:
    """Calibrated (P_s1, P_s2, P_rescue, P_harm, E[dt_+]) predictor for one entry branch (`turn0` or `mid`)."""

    def __init__(
        self,
        *,
        pca_dim: int = 16,
        reg_c: float = 0.10,
        aux_weight: float = 0.35,
        dt_alpha: float = 10.0,
        platt_w: float = 0.55,
        iso_w: float = 0.45,
        seed: int = 42,
    ) -> None:
        self.reg_c = float(reg_c)
        self.dt_alpha = float(dt_alpha)
        self.platt_w = float(platt_w)
        self.iso_w = float(iso_w)
        self.seed = int(seed)
        self.pipe = _BranchFeaturePipe(pca_dim=pca_dim, aux_weight=aux_weight, seed=seed)
        self.b_s1: dict[str, Any] = {}
        self.b_s2: dict[str, Any] = {}
        self.b_harm: dict[str, Any] = {}
        self.b_rescue: dict[str, Any] = {}
        self.m_dt: Ridge | None = None

    def fit(self, h_first: np.ndarray, h_mean: np.ndarray, aux: np.ndarray, r_s1: np.ndarray, r_s2: np.ndarray, t_s1: np.ndarray, t_s2: np.ndarray, w: np.ndarray) -> "_CalibratedBranchModel":
        X = self.pipe.fit_transform(h_first, h_mean, aux)
        y_s1 = (r_s1 > 0.5).astype(int)
        y_s2 = (r_s2 > 0.5).astype(int)
        y_harm = ((r_s1 > 0.5) & (r_s2 < 0.5)).astype(int)
        y_rescue = ((r_s1 < 0.5) & (r_s2 > 0.5)).astype(int)
        dt = np.maximum(0.0, t_s2 - t_s1).astype(np.float32)
        self.b_s1 = _fit_platt_isotonic(X, y_s1, w, self.reg_c, self.seed)
        self.b_s2 = _fit_platt_isotonic(X, y_s2, w, self.reg_c, self.seed + 13)
        self.b_harm = _fit_platt_isotonic(X, y_harm, w, self.reg_c, self.seed + 29)
        self.b_rescue = _fit_platt_isotonic(X, y_rescue, w, self.reg_c, self.seed + 43)
        self.m_dt = Ridge(alpha=self.dt_alpha, random_state=self.seed)
        self.m_dt.fit(X, dt, sample_weight=w)
        return self

    def predict(self, h_first: np.ndarray, h_mean: np.ndarray, aux: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        assert self.m_dt is not None
        X = self.pipe.transform(h_first, h_mean, aux)
        p_s1 = _predict_platt_isotonic(self.b_s1, X, self.platt_w, self.iso_w)
        p_s2 = _predict_platt_isotonic(self.b_s2, X, self.platt_w, self.iso_w)
        p_harm = _predict_platt_isotonic(self.b_harm, X, self.platt_w, self.iso_w)
        if getattr(self, "b_rescue", None):
            p_rescue = _predict_platt_isotonic(self.b_rescue, X, self.platt_w, self.iso_w)
            dr = (0.5 * (p_s2 - p_s1) + 0.5 * (p_rescue - p_harm)).astype(np.float64)
        else:
            dr = (p_s2 - p_s1).astype(np.float64)
        dt_plus = np.clip(self.m_dt.predict(X), 0.0, 450.0).astype(np.float64)
        return dr, dt_plus, p_harm, p_s1, p_s2


def _oof_predict_branch(
    h_first: np.ndarray,
    h_mean: np.ndarray,
    aux: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    t_s1: np.ndarray,
    t_s2: np.ndarray,
    w: np.ndarray,
    *,
    n_folds: int = 5,
    pca_dim: int = 16,
    reg_c: float = 0.10,
    aux_weight: float = 0.35,
    dt_alpha: float = 10.0,
    seed: int = 42,
) -> tuple[_CalibratedBranchModel, np.ndarray, np.ndarray, np.ndarray]:
    n = len(r_s1)
    # Stratify on joint outcome (r_s1, r_s2) in {0, 1, 2, 3}
    strat = ((r_s1 > 0.5).astype(int) * 2 + (r_s2 > 0.5).astype(int))
    # Fallback to binary r_s1 if any stratum has < 2 samples
    _, cnts = np.unique(strat, return_counts=True)
    if len(cnts) < 2 or int(cnts.min()) < 2:
        strat = (r_s2 > 0.5).astype(int)
        _, cnts = np.unique(strat, return_counts=True)

    k = min(int(n_folds), int(cnts.min())) if len(cnts) >= 2 else 1
    oof_dr = np.zeros(n, dtype=np.float64)
    oof_dt = np.zeros(n, dtype=np.float64)
    oof_harm = np.ones(n, dtype=np.float64)

    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for f_i, (tr, va) in enumerate(skf.split(np.zeros(n), strat)):
            fm = _CalibratedBranchModel(
                pca_dim=pca_dim, reg_c=reg_c, aux_weight=aux_weight, dt_alpha=dt_alpha, seed=seed + f_i * 17
            )
            fm.fit(h_first[tr], h_mean[tr], aux[tr], r_s1[tr], r_s2[tr], t_s1[tr], t_s2[tr], w[tr])
            dr, dt_p, ph, _, _ = fm.predict(h_first[va], h_mean[va], aux[va])
            oof_dr[va], oof_dt[va], oof_harm[va] = dr, dt_p, ph
    else:
        fm = _CalibratedBranchModel(
            pca_dim=pca_dim, reg_c=reg_c, aux_weight=aux_weight, dt_alpha=dt_alpha, seed=seed
        )
        fm.fit(h_first, h_mean, aux, r_s1, r_s2, t_s1, t_s2, w)
        oof_dr, oof_dt, oof_harm, _, _ = fm.predict(h_first, h_mean, aux)

    full_model = _CalibratedBranchModel(
        pca_dim=pca_dim, reg_c=reg_c, aux_weight=aux_weight, dt_alpha=dt_alpha, seed=seed
    )
    full_model.fit(h_first, h_mean, aux, r_s1, r_s2, t_s1, t_s2, w)
    return full_model, oof_dr, oof_dt, oof_harm


def calibrate_2d_dp_monotone_envelope(
    oof_dr: np.ndarray,
    oof_dt_plus: np.ndarray,
    oof_harm: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    t_s1: np.ndarray,
    t_s2: np.ndarray,
    w: np.ndarray,
    *,
    lambdas: tuple[float, ...] = DEFAULT_PARETO_LAMBDAS,
    total_episodes: int,
    total_normal: int,
    max_harm_pct: float = 0.25,
    max_interv_pct: float = 35.0,
    ep_ids: np.ndarray | None = None,
    is_turn0: np.ndarray | None = None,
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    """2D-DP Joint Monotone Threshold Calibration enforcing strict OOF harm <= max_harm_pct (0.25%).

    Provably enforces:
      tau(lam_0) <= tau(lam_1) <= ... <= tau(lam_{M-1})
      eta(lam_0) >= eta(lam_1) >= ... >= eta(lam_{M-1})
    """
    ord_lams = sorted(float(l) for l in lambdas)
    all_adv_min = float(np.min(oof_dr - ord_lams[-1] * oof_dt_plus)) - 0.05
    all_adv_max = float(np.max(oof_dr)) + 0.05
    sentinel_tau = all_adv_max + 1.0
    tau_grid = np.unique(
        np.concatenate(
            [
                np.linspace(all_adv_min, all_adv_max, 55),
                np.quantile(oof_dr, np.linspace(0.0, 1.0, 41)) - 1e-6,
                [sentinel_tau],
            ]
        )
    )
    eta_grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.01, 0.45, 23),
                np.quantile(oof_harm, np.linspace(0.0, 1.0, 25)) + 1e-6,
                [1.0],
            ]
        )
    )

    # Precompute episode-level Turn-0 -> Mid-Episode pairing indices so Mid-Ep never double-counts a Turn-0 trigger
    mid_to_t0_idx: np.ndarray | None = None
    if ep_ids is not None and is_turn0 is not None:
        t0_map: dict[str, int] = {}
        for idx_i, (eid, t0_f) in enumerate(zip(ep_ids, is_turn0)):
            if bool(t0_f):
                t0_map[str(eid)] = idx_i
        if t0_map:
            mid_to_t0_idx = np.full(len(ep_ids), -1, dtype=np.int32)
            for idx_i, (eid, t0_f) in enumerate(zip(ep_ids, is_turn0)):
                if (not bool(t0_f)) and (str(eid) in t0_map):
                    mid_to_t0_idx[idx_i] = t0_map[str(eid)]
    has_mid_pair = (mid_to_t0_idx is not None) and bool(np.any(mid_to_t0_idx >= 0))
    mid_mask_idx = np.nonzero(mid_to_t0_idx >= 0)[0] if has_mid_pair and mid_to_t0_idx is not None else None
    t0_partner_idx = mid_to_t0_idx[mid_mask_idx] if (mid_mask_idx is not None and mid_to_t0_idx is not None) else None

    n_t = len(tau_grid)
    n_e = len(eta_grid)
    neg_inf = -1e18
    dt_excess = np.maximum(0.0, t_s2 - t_s1)

    util_tables: list[np.ndarray] = []
    metric_tables: list[dict[tuple[int, int], dict[str, float]]] = []

    for lam in ord_lams:
        adv = oof_dr - lam * oof_dt_plus
        # Positive excess latency penalty ONLY (never reward failing faster on both-fail episodes!) + tiny tie-breaker
        dj = (r_s2 - r_s1) - lam * dt_excess - 1e-4
        U = np.full((n_t, n_e), neg_inf, dtype=np.float64)
        mt: dict[tuple[int, int], dict[str, float]] = {}
        for ei, eta in enumerate(eta_grid):
            hm_ok = oof_harm <= float(eta)
            for ti, tau in enumerate(tau_grid):
                sw = (adv > float(tau)) & hm_ok
                if has_mid_pair and mid_mask_idx is not None and t0_partner_idx is not None:
                    sw = sw.copy()
                    sw[mid_mask_idx] &= ~sw[t0_partner_idx]
                proj_int = float(np.sum(w[sw]))
                proj_int_pct = 100.0 * proj_int / max(1, total_episodes)
                harm_m = sw & (r_s1 > 0.5) & (r_s2 < 0.5)
                proj_harm = float(np.sum(w[harm_m]))
                proj_harm_pct = 100.0 * proj_harm / max(1, total_normal)
                resc_m = sw & (r_s1 < 0.5) & (r_s2 > 0.5)
                proj_resc = float(np.sum(w[resc_m]))
                if proj_harm_pct <= max_harm_pct + 1e-9 and proj_int_pct <= max_interv_pct + 1e-9:
                    nu = float(np.sum(w[sw] * dj[sw]))
                    U[ti, ei] = nu
                    mt[(ti, ei)] = {
                        "net_utility": round(nu, 4),
                        "proj_rescue": round(proj_resc, 2),
                        "proj_harm": round(proj_harm, 2),
                        "proj_harm_pct": round(proj_harm_pct, 4),
                        "proj_interv": round(proj_int, 2),
                        "proj_interv_pct": round(proj_int_pct, 3),
                    }
        util_tables.append(U)
        metric_tables.append(mt)

    m_cnt = len(ord_lams)
    dp = np.full((m_cnt, n_t, n_e), neg_inf, dtype=np.float64)
    back = np.full((m_cnt, n_t, n_e, 2), -1, dtype=np.int32)
    dp[0] = util_tables[0]

    for m in range(1, m_cnt):
        prev = dp[m - 1]
        # Prefix max over ti' <= ti and suffix max over ei' >= ei
        best_val = np.full((n_t, n_e), neg_inf, dtype=np.float64)
        best_ti = np.full((n_t, n_e), -1, dtype=np.int32)
        best_ei = np.full((n_t, n_e), -1, dtype=np.int32)

        for ti in range(n_t):
            for ei in range(n_e - 1, -1, -1):
                v = prev[ti, ei]
                bt, be = ti, ei
                if ti > 0 and best_val[ti - 1, ei] > v:
                    v = best_val[ti - 1, ei]
                    bt = best_ti[ti - 1, ei]
                    be = best_ei[ti - 1, ei]
                if ei + 1 < n_e and best_val[ti, ei + 1] > v:
                    v = best_val[ti, ei + 1]
                    bt = best_ti[ti, ei + 1]
                    be = best_ei[ti, ei + 1]
                best_val[ti, ei] = v
                best_ti[ti, ei] = bt
                best_ei[ti, ei] = be

        cur_u = util_tables[m]
        valid = (cur_u > neg_inf / 2.0) & (best_val > neg_inf / 2.0)
        dp[m][valid] = cur_u[valid] + best_val[valid]
        back[m, :, :, 0] = best_ti
        back[m, :, :, 1] = best_ei

    # Backtrack optimal monotone trajectory across lambdas
    flat_best = int(np.argmax(dp[m_cnt - 1]))
    ti_cur, ei_cur = divmod(flat_best, n_e)
    chosen: list[tuple[int, int]] = [(ti_cur, ei_cur)]
    for m in range(m_cnt - 1, 0, -1):
        pt, pe = int(back[m, ti_cur, ei_cur, 0]), int(back[m, ti_cur, ei_cur, 1])
        if pt < 0 or pe < 0:
            pt, pe = n_t - 1, 0
        chosen.append((pt, pe))
        ti_cur, ei_cur = pt, pe
    chosen.reverse()

    params_by_lam: dict[float, dict[str, float]] = {}
    oof_by_lam: dict[float, dict[str, float]] = {}
    for m, lam in enumerate(ord_lams):
        ti_m, ei_m = chosen[m]
        k_lam = round(lam, 6)
        params_by_lam[k_lam] = {"tau": float(tau_grid[ti_m]), "eta": float(eta_grid[ei_m])}
        oof_by_lam[k_lam] = dict(metric_tables[m].get((ti_m, ei_m), {"net_utility": 0.0, "proj_rescue": 0.0, "proj_harm": 0.0, "proj_harm_pct": 0.0, "proj_interv": 0.0, "proj_interv_pct": 0.0}))

    return params_by_lam, oof_by_lam


class ModeRouterDojo:
    """Unified Dual-Entry (Turn-0 + Mid-Episode) Endogenous Monotone Router for RoboDojo Plan B."""

    def __init__(
        self,
        *,
        turn0_model: _CalibratedBranchModel | None,
        mid_model: _CalibratedBranchModel | None,
        params_by_lambda: dict[float, dict[str, float]],
        oof_summary: dict[str, Any],
        locked_lambda: float = 0.0003,
        enable_turn0: bool = True,
        enable_mid: bool = True,
        mid_params_by_lambda: dict[float, dict[str, float]] | None = None,
    ) -> None:
        self.turn0_model = turn0_model
        self.mid_model = mid_model
        self.params_by_lambda = {round(float(k), 6): dict(v) for k, v in params_by_lambda.items()}
        self.mid_params_by_lambda = {
            round(float(k), 6): dict(v) for k, v in (mid_params_by_lambda or params_by_lambda).items()
        }
        self.oof_summary = dict(oof_summary)
        self.locked_lambda = round(float(locked_lambda), 6)
        self.enable_turn0 = bool(enable_turn0)
        self.enable_mid = bool(enable_mid)

    def params_for_lambda(self, lam: float | None = None, *, entry_type: str | None = None) -> tuple[float, float]:
        target = self.locked_lambda if lam is None else round(float(lam), 6)
        use_mid = (entry_type == "mid_episode") or (entry_type is None and self.turn0_model is None)
        table = (getattr(self, "mid_params_by_lambda", None) or self.params_by_lambda) if use_mid else self.params_by_lambda
        if target in table:
            p = table[target]
            return float(p["tau"]), float(p["eta"])
        nearest = min(table.keys(), key=lambda x: abs(x - target))
        p = table[nearest]
        return float(p["tau"]), float(p["eta"])

    @staticmethod
    def pack_turn0_aux(
        h_std_norm: np.ndarray,
        flow_disp_6: np.ndarray,
        chunk_8: np.ndarray,
        qpos_14: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(h_std_norm, dtype=np.float32).reshape(-1, 1),
                np.asarray(flow_disp_6, dtype=np.float32).reshape(-1, 6),
                np.asarray(chunk_8, dtype=np.float32).reshape(-1, 8),
                np.asarray(qpos_14, dtype=np.float32).reshape(-1, 14),
            ],
            axis=1,
        )

    @staticmethod
    def pack_mid_aux(
        h_std_norm: np.ndarray,
        kin_19: np.ndarray,
        trig_3: np.ndarray,
        chunk_8: np.ndarray,
        ext_motion_3: np.ndarray,
    ) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(h_std_norm, dtype=np.float32).reshape(-1, 1),
                np.asarray(kin_19, dtype=np.float32).reshape(-1, 19),
                np.asarray(trig_3, dtype=np.float32).reshape(-1, 3),
                np.asarray(chunk_8, dtype=np.float32).reshape(-1, 8),
                np.asarray(ext_motion_3, dtype=np.float32).reshape(-1, 3),
            ],
            axis=1,
        )

    def score_turn0_single(
        self,
        *,
        h_first: np.ndarray,
        h_mean: np.ndarray,
        h_std_norm: float,
        flow_disp_6: np.ndarray,
        chunk_8: np.ndarray,
        qpos_14: np.ndarray,
        lam: float | None = None,
    ) -> dict[str, Any]:
        use_lam = self.locked_lambda if lam is None else float(lam)
        tau, eta = self.params_for_lambda(use_lam, entry_type="turn0")
        if (not self.enable_turn0) or (self.turn0_model is None):
            return {
                "entry_type": "turn0",
                "switch_to_code": False,
                "advantage": -1.0,
                "pred_delta_sr": 0.0,
                "pred_dt_plus": 0.0,
                "pred_harm_prob": 1.0,
                "tau": round(tau, 5),
                "eta": round(eta, 5),
                "lambda": round(use_lam, 6),
            }
        aux = self.pack_turn0_aux(
            np.asarray([h_std_norm], dtype=np.float32),
            np.asarray(flow_disp_6, dtype=np.float32).reshape(1, 6),
            np.asarray(chunk_8, dtype=np.float32).reshape(1, 8),
            np.asarray(qpos_14, dtype=np.float32).reshape(1, 14),
        )
        dr, dt_p, ph, p_s1, p_s2 = self.turn0_model.predict(
            np.asarray(h_first, dtype=np.float32).reshape(1, -1),
            np.asarray(h_mean, dtype=np.float32).reshape(1, -1),
            aux,
        )
        adv = float(dr[0] - use_lam * dt_p[0])
        sw = bool((adv > tau) and (float(ph[0]) <= eta))
        return {
            "entry_type": "turn0",
            "switch_to_code": sw,
            "advantage": round(adv, 5),
            "pred_delta_sr": round(float(dr[0]), 5),
            "pred_p_s1": round(float(p_s1[0]), 5),
            "pred_p_s2": round(float(p_s2[0]), 5),
            "pred_dt_plus": round(float(dt_p[0]), 2),
            "pred_harm_prob": round(float(ph[0]), 5),
            "tau": round(tau, 5),
            "eta": round(eta, 5),
            "lambda": round(use_lam, 6),
        }

    def score_mid_single(
        self,
        *,
        h_first: np.ndarray,
        h_mean: np.ndarray,
        h_std_norm: float,
        kin_19: np.ndarray,
        trig_3: np.ndarray,
        chunk_8: np.ndarray,
        ext_motion_3: np.ndarray | None = None,
        lam: float | None = None,
    ) -> dict[str, Any]:
        use_lam = self.locked_lambda if lam is None else float(lam)
        tau, eta = self.params_for_lambda(use_lam, entry_type="mid_episode")
        if (not self.enable_mid) or (self.mid_model is None):
            return {
                "entry_type": "mid_episode",
                "switch_to_code": False,
                "advantage": -1.0,
                "pred_delta_sr": 0.0,
                "pred_dt_plus": 0.0,
                "pred_harm_prob": 1.0,
                "tau": round(tau, 5),
                "eta": round(eta, 5),
                "lambda": round(use_lam, 6),
            }
        em3 = np.zeros(3, dtype=np.float32) if ext_motion_3 is None else np.asarray(ext_motion_3, dtype=np.float32).reshape(3)
        aux = self.pack_mid_aux(
            np.asarray([h_std_norm], dtype=np.float32),
            np.asarray(kin_19, dtype=np.float32).reshape(1, 19),
            np.asarray(trig_3, dtype=np.float32).reshape(1, 3),
            np.asarray(chunk_8, dtype=np.float32).reshape(1, 8),
            em3.reshape(1, 3),
        )
        dr, dt_p, ph, p_s1, p_s2 = self.mid_model.predict(
            np.asarray(h_first, dtype=np.float32).reshape(1, -1),
            np.asarray(h_mean, dtype=np.float32).reshape(1, -1),
            aux,
        )
        adv = float(dr[0] - use_lam * dt_p[0])
        sw = bool((adv > tau) and (float(ph[0]) <= eta))
        return {
            "entry_type": "mid_episode",
            "switch_to_code": sw,
            "advantage": round(adv, 5),
            "pred_delta_sr": round(float(dr[0]), 5),
            "pred_p_s1": round(float(p_s1[0]), 5),
            "pred_p_s2": round(float(p_s2[0]), 5),
            "pred_dt_plus": round(float(dt_p[0]), 2),
            "pred_harm_prob": round(float(ph[0]), 5),
            "tau": round(tau, 5),
            "eta": round(eta, 5),
            "lambda": round(use_lam, 6),
        }

    # Drop-in alias for PlanBEndogenousRouter compatibility
    def score_single(self, **kwargs: Any) -> dict[str, Any]:
        return self.score_mid_single(**kwargs)

    @classmethod
    def fit_joint(
        cls,
        *,
        turn0_data: dict[str, np.ndarray] | None,
        mid_data: dict[str, np.ndarray] | None,
        total_episodes: int,
        total_normal: int,
        lambdas: tuple[float, ...] = DEFAULT_PARETO_LAMBDAS,
        max_harm_pct: float = 0.25,
        max_interv_pct: float = 35.0,
        locked_lambda: float = 0.0003,
        pca_dim: int = 16,
        reg_c: float = 0.10,
        aux_weight: float = 0.35,
        dt_alpha: float = 10.0,
        seed: int = 42,
    ) -> "ModeRouterDojo":
        """Fit Turn-0 & Mid-Episode Platt+Isotonic heads with per-branch 2D-DP monotone envelopes & sequential OOF eval."""
        t0_model: _CalibratedBranchModel | None = None
        params_t0: dict[float, dict[str, float]] | None = None
        oof_t0: dict[float, dict[str, float]] | None = None
        t0_oof_pack: dict[str, np.ndarray] | None = None

        if turn0_data is not None and len(turn0_data["r_s1"]) >= 6:
            aux0 = cls.pack_turn0_aux(
                turn0_data["h_std_norm"],
                turn0_data["flow_disp_6"],
                turn0_data["chunk_8"],
                turn0_data["qpos_14"],
            )
            t0_model, dr0, dt0, ph0 = _oof_predict_branch(
                turn0_data["h_first"],
                turn0_data["h_mean"],
                aux0,
                turn0_data["r_s1"],
                turn0_data["r_s2"],
                turn0_data["t_s1"],
                turn0_data["t_s2"],
                turn0_data["sample_weight"],
                pca_dim=pca_dim,
                reg_c=reg_c,
                aux_weight=aux_weight,
                dt_alpha=dt_alpha,
                seed=seed,
            )
            params_t0, oof_t0 = calibrate_2d_dp_monotone_envelope(
                dr0,
                dt0,
                ph0,
                turn0_data["r_s1"],
                turn0_data["r_s2"],
                turn0_data["t_s1"],
                turn0_data["t_s2"],
                turn0_data["sample_weight"],
                lambdas=lambdas,
                total_episodes=total_episodes,
                total_normal=total_normal,
                max_harm_pct=max_harm_pct,
                max_interv_pct=max_interv_pct,
            )
            t0_oof_pack = {
                "dr": dr0,
                "dt": dt0,
                "ph": ph0,
                "r1": turn0_data["r_s1"],
                "r2": turn0_data["r_s2"],
                "t1": turn0_data["t_s1"],
                "t2": turn0_data["t_s2"],
                "w": turn0_data["sample_weight"],
                "ep_id": np.asarray(turn0_data["ep_id"], dtype=object) if "ep_id" in turn0_data else np.arange(len(dr0), dtype=object),
            }

        m_model: _CalibratedBranchModel | None = None
        params_mid: dict[float, dict[str, float]] | None = None
        oof_mid: dict[float, dict[str, float]] | None = None
        mid_oof_pack: dict[str, np.ndarray] | None = None

        if mid_data is not None and len(mid_data["r_s1"]) >= 6:
            auxm = cls.pack_mid_aux(
                mid_data["h_std_norm"],
                mid_data["kin_19"],
                mid_data["trig_3"],
                mid_data["chunk_8"],
                mid_data["ext_motion_3"],
            )
            m_model, drm, dtm, phm = _oof_predict_branch(
                mid_data["h_first"],
                mid_data["h_mean"],
                auxm,
                mid_data["r_s1"],
                mid_data["r_s2"],
                mid_data["t_s1"],
                mid_data["t_s2"],
                mid_data["sample_weight"],
                pca_dim=pca_dim,
                reg_c=reg_c,
                aux_weight=aux_weight,
                dt_alpha=dt_alpha,
                seed=seed,
            )
            params_mid, oof_mid = calibrate_2d_dp_monotone_envelope(
                drm,
                dtm,
                phm,
                mid_data["r_s1"],
                mid_data["r_s2"],
                mid_data["t_s1"],
                mid_data["t_s2"],
                mid_data["sample_weight"],
                lambdas=lambdas,
                total_episodes=total_episodes,
                total_normal=total_normal,
                max_harm_pct=max_harm_pct,
                max_interv_pct=max_interv_pct,
            )
            mid_oof_pack = {
                "dr": drm,
                "dt": dtm,
                "ph": phm,
                "r1": mid_data["r_s1"],
                "r2": mid_data["r_s2"],
                "t1": mid_data["t_s1"],
                "t2": mid_data["t_s2"],
                "w": mid_data["sample_weight"],
                "ep_id": np.asarray(mid_data["ep_id"], dtype=object) if "ep_id" in mid_data else np.arange(len(drm), dtype=object),
            }

        assert (params_t0 is not None) or (params_mid is not None), "At least one of turn0_data or mid_data must have >= 6 rows"

        # Verify strict monotonicity across ordered lambdas for every fitted branch
        for p_tbl in (params_t0, params_mid):
            if p_tbl is None:
                continue
            ol = sorted(p_tbl.keys())
            taus = [p_tbl[l]["tau"] for l in ol]
            etas = [p_tbl[l]["eta"] for l in ol]
            assert all(a <= b + 1e-12 for a, b in zip(taus[:-1], taus[1:])), f"tau non-monotone: {taus}"
            assert all(a >= b - 1e-12 for a, b in zip(etas[:-1], etas[1:])), f"eta non-monotone: {etas}"

        primary_params = params_t0 if params_t0 is not None else params_mid
        assert primary_params is not None
        mid_params_final = params_mid if params_mid is not None else primary_params

        # Exact sequential episode-level OOF evaluation across all ordered lambdas (Turn-0 -> Mid-Ep if not switched at Turn-0)
        ord_lams = sorted(primary_params.keys())
        combined_oof: dict[float, dict[str, float]] = {}
        for lam in ord_lams:
            t0_switched_eps: set[str] = set()
            nu_tot, resc_tot, harm_tot, int_tot = 0.0, 0.0, 0.0, 0.0
            if t0_oof_pack is not None and params_t0 is not None:
                tau0, eta0 = params_t0[lam]["tau"], params_t0[lam]["eta"]
                sw0 = ((t0_oof_pack["dr"] - lam * t0_oof_pack["dt"]) > tau0) & (t0_oof_pack["ph"] <= eta0)
                for eid in t0_oof_pack["ep_id"][sw0]:
                    t0_switched_eps.add(str(eid))
                dj0 = (t0_oof_pack["r2"] - t0_oof_pack["r1"]) - lam * np.maximum(0.0, t0_oof_pack["t2"] - t0_oof_pack["t1"])
                w0 = t0_oof_pack["w"]
                nu_tot += float(np.sum(w0[sw0] * dj0[sw0]))
                resc_tot += float(np.sum(w0[sw0 & (t0_oof_pack["r1"] < 0.5) & (t0_oof_pack["r2"] > 0.5)]))
                harm_tot += float(np.sum(w0[sw0 & (t0_oof_pack["r1"] > 0.5) & (t0_oof_pack["r2"] < 0.5)]))
                int_tot += float(np.sum(w0[sw0]))
            if mid_oof_pack is not None and params_mid is not None:
                taum, etam = params_mid[lam]["tau"], params_mid[lam]["eta"]
                swm = ((mid_oof_pack["dr"] - lam * mid_oof_pack["dt"]) > taum) & (mid_oof_pack["ph"] <= etam)
                if t0_switched_eps:
                    not_t0 = np.array([str(eid) not in t0_switched_eps for eid in mid_oof_pack["ep_id"]], dtype=bool)
                    swm = swm & not_t0
                djm = (mid_oof_pack["r2"] - mid_oof_pack["r1"]) - lam * np.maximum(0.0, mid_oof_pack["t2"] - mid_oof_pack["t1"])
                wm = mid_oof_pack["w"]
                nu_tot += float(np.sum(wm[swm] * djm[swm]))
                resc_tot += float(np.sum(wm[swm & (mid_oof_pack["r1"] < 0.5) & (mid_oof_pack["r2"] > 0.5)]))
                harm_tot += float(np.sum(wm[swm & (mid_oof_pack["r1"] > 0.5) & (mid_oof_pack["r2"] < 0.5)]))
                int_tot += float(np.sum(wm[swm]))
            harm_pct = 100.0 * harm_tot / max(1, total_normal)
            int_pct = 100.0 * int_tot / max(1, total_episodes)
            assert harm_pct <= max_harm_pct + 1e-6, f"Combined OOF harm {harm_pct:.3f}% exceeded {max_harm_pct}% at lam={lam}"
            combined_oof[lam] = {
                "net_utility": round(nu_tot, 4),
                "proj_rescue": round(resc_tot, 2),
                "proj_harm": round(harm_tot, 2),
                "proj_harm_pct": round(harm_pct, 4),
                "proj_interv": round(int_tot, 2),
                "proj_interv_pct": round(int_pct, 3),
            }

        oof_summary = {
            "total_episodes": int(total_episodes),
            "total_normal": int(total_normal),
            "n_turn0_rows": int(len(turn0_data["r_s1"])) if turn0_data is not None else 0,
            "n_mid_rows": int(len(mid_data["r_s1"])) if mid_data is not None else 0,
            "max_harm_pct_constraint": float(max_harm_pct),
            "params_by_lambda": {str(k): v for k, v in primary_params.items()},
            "mid_params_by_lambda": {str(k): v for k, v in mid_params_final.items()},
            "oof_by_lambda": {str(k): v for k, v in combined_oof.items()},
            "turn0_oof_by_lambda": ({str(k): v for k, v in oof_t0.items()} if oof_t0 is not None else None),
            "mid_oof_by_lambda": ({str(k): v for k, v in oof_mid.items()} if oof_mid is not None else None),
            "monotone_envelope_verified": True,
        }
        return cls(
            turn0_model=t0_model,
            mid_model=m_model,
            params_by_lambda=primary_params,
            mid_params_by_lambda=mid_params_final,
            oof_summary=oof_summary,
            locked_lambda=locked_lambda,
            enable_turn0=(t0_model is not None),
            enable_mid=(m_model is not None),
        )


__all__ = [
    "DEFAULT_PARETO_LAMBDAS",
    "ModeRouterDojo",
    "calibrate_2d_dp_monotone_envelope",
    "load_router_pickle",
]


def load_router_pickle(path: Path | str | None) -> Any:
    """Load a pickled RoboDojo router (returns ``None`` when the file is absent)."""
    if path is None or not Path(path).is_file():
        return None
    with Path(path).open("rb") as f:
        return pickle.load(f)
