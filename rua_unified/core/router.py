"""Unified Endogenous State-Forking Router with Platt+Isotonic Calibration & Monotone Threshold Envelopes.

Shared 100% across all benchmarks & embodiments:
  - Input: shared VLM query hidden features (h_first, h_mean, h_std_norm) + normalized 19D kinematics +
    3D trigger reason + 8D normalized predicted-chunk kinematics
  - Calibrated heads: Platt (sigmoid) + Isotonic 55/45 blended probabilities for P(R_S1=1|s), P(R_S2=1|s),
    P(Harm=1|s), plus Ridge non-negative overhead E[Delta_T_+(s)] = max(0, E[T_S2 - T_S1 | s])
  - Monotone Threshold Envelope Constraint across lambda_1 < lambda_2 < ... < lambda_M:
        tau_0(lambda_1) <= tau_0(lambda_2) <= ... <= tau_0(lambda_M)
        eta(lambda_1)   >= eta(lambda_2)   >= ... >= eta(lambda_M)
    Provably guarantees Switch(s; lambda_b) => Switch(s; lambda_a) for ALL lambda_a < lambda_b,
    completely eliminating high-lambda non-monotonic intervention spikes!
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from rua_unified.embodiment import load_shared_hyperparams


class UnifiedEndogenousFeaturePipeline:
    """Zero-re-encoding endogenous hidden PCA + normalized kinematic feature scaler."""

    def __init__(self, *, use_hidden: bool = True, pca_dim: int = 24, seed: int = 42) -> None:
        self.use_hidden = bool(use_hidden)
        self.pca_dim = int(pca_dim)
        self.seed = int(seed)
        self.h_scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.k_scaler: StandardScaler | None = None

    def _concat_kin(self, kin_19: np.ndarray, trig_3: np.ndarray, chunk_8: np.ndarray, h_std_norm: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(kin_19, dtype=np.float32),
                np.asarray(trig_3, dtype=np.float32),
                np.asarray(chunk_8, dtype=np.float32),
                np.asarray(h_std_norm, dtype=np.float32).reshape(-1, 1),
            ],
            axis=1,
        )

    def fit_transform(
        self,
        h_first: np.ndarray,
        h_mean: np.ndarray,
        h_std_norm: np.ndarray,
        kin_19: np.ndarray,
        trig_3: np.ndarray,
        chunk_8: np.ndarray,
    ) -> np.ndarray:
        k_mat = self._concat_kin(kin_19, trig_3, chunk_8, h_std_norm)
        self.k_scaler = StandardScaler()
        k_z = self.k_scaler.fit_transform(k_mat)
        if not self.use_hidden:
            return k_z.astype(np.float32)

        h_cat = np.concatenate([np.asarray(h_first, dtype=np.float32), np.asarray(h_mean, dtype=np.float32)], axis=1)
        self.h_scaler = StandardScaler()
        h_z = self.h_scaler.fit_transform(h_cat)
        n_comp = max(1, min(self.pca_dim, h_z.shape[0] - 1, h_z.shape[1]))
        self.pca = PCA(n_components=n_comp, random_state=self.seed)
        h_p = self.pca.fit_transform(h_z)
        return np.concatenate([h_p, k_z], axis=1).astype(np.float32)

    def transform(
        self,
        h_first: np.ndarray,
        h_mean: np.ndarray,
        h_std_norm: np.ndarray,
        kin_19: np.ndarray,
        trig_3: np.ndarray,
        chunk_8: np.ndarray,
    ) -> np.ndarray:
        assert self.k_scaler is not None
        k_z = self.k_scaler.transform(self._concat_kin(kin_19, trig_3, chunk_8, h_std_norm))
        if not self.use_hidden:
            return k_z.astype(np.float32)
        assert self.h_scaler is not None and self.pca is not None
        h_cat = np.concatenate([np.asarray(h_first, dtype=np.float32), np.asarray(h_mean, dtype=np.float32)], axis=1)
        h_p = self.pca.transform(self.h_scaler.transform(h_cat))
        return np.concatenate([h_p, k_z], axis=1).astype(np.float32)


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


class _CalibratedRouterFold:
    def __init__(
        self,
        *,
        reg_c: float,
        dt_alpha: float,
        pca_dim: int,
        use_hidden: bool,
        platt_w: float,
        iso_w: float,
        seed: int,
    ) -> None:
        self.reg_c = float(reg_c)
        self.dt_alpha = float(dt_alpha)
        self.platt_w = float(platt_w)
        self.iso_w = float(iso_w)
        self.seed = int(seed)
        self.pipe = UnifiedEndogenousFeaturePipeline(use_hidden=use_hidden, pca_dim=pca_dim, seed=seed)
        self.b_s1: dict[str, Any] = {}
        self.b_s2: dict[str, Any] = {}
        self.b_harm: dict[str, Any] = {}
        self.m_dt: Ridge | None = None

    def fit(self, data: dict[str, np.ndarray], idx: np.ndarray) -> "_CalibratedRouterFold":
        X = self.pipe.fit_transform(
            data["h_first"][idx], data["h_mean"][idx], data["h_std_norm"][idx],
            data["kin_19"][idx], data["trig_3"][idx], data["chunk_8"][idx],
        )
        r_s1 = (data["r_s1"][idx] > 0.5).astype(int)
        r_s2 = (data["r_s2"][idx] > 0.5).astype(int)
        y_harm = ((data["r_s1"][idx] > 0.5) & (data["r_s2"][idx] < 0.5)).astype(int)
        dt = (data["t_s2"][idx] - data["t_s1"][idx]).astype(np.float32)
        w = data["sample_weight"][idx].astype(np.float64)

        self.b_s1 = _fit_platt_isotonic(X, r_s1, w, self.reg_c, self.seed)
        self.b_s2 = _fit_platt_isotonic(X, r_s2, w, self.reg_c, self.seed + 13)
        self.b_harm = _fit_platt_isotonic(X, y_harm, w, self.reg_c, self.seed + 29)
        self.m_dt = Ridge(alpha=self.dt_alpha, random_state=self.seed)
        self.m_dt.fit(X, dt, sample_weight=w)
        return self

    def predict_components(self, data: dict[str, np.ndarray], idx: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.m_dt is not None
        sl = slice(None) if idx is None else idx
        X = self.pipe.transform(
            data["h_first"][sl], data["h_mean"][sl], data["h_std_norm"][sl],
            data["kin_19"][sl], data["trig_3"][sl], data["chunk_8"][sl],
        )
        p_s1 = _predict_platt_isotonic(self.b_s1, X, self.platt_w, self.iso_w)
        p_s2 = _predict_platt_isotonic(self.b_s2, X, self.platt_w, self.iso_w)
        p_harm = _predict_platt_isotonic(self.b_harm, X, self.platt_w, self.iso_w)
        dr = (p_s2 - p_s1).astype(np.float64)
        # Non-negative overhead projection guarantees (dr - lambda * dt_plus) is strictly non-increasing in lambda!
        dt_plus = np.clip(self.m_dt.predict(X), 0.0, 400.0).astype(np.float64)
        return dr, dt_plus, p_harm


def calibrate_monotone_threshold_envelope(
    oof_dr: np.ndarray,
    oof_dt_plus: np.ndarray,
    oof_harm: np.ndarray,
    r_s1: np.ndarray,
    r_s2: np.ndarray,
    t_s1: np.ndarray,
    t_s2: np.ndarray,
    w: np.ndarray,
    *,
    lambdas: tuple[float, ...],
    total_episodes: int,
    total_normal: int,
    max_harm_pct: float = 0.5,
    max_interv_pct: float = 13.0,
) -> tuple[dict[float, dict[str, float]], dict[float, dict[str, float]]]:
    """Joint monotone OOF threshold calibration over ordered lambdas via dynamic programming.

    Enforces:
      tau_0(lambda_0) <= tau_0(lambda_1) <= ... <= tau_0(lambda_{M-1})
      eta(lambda_0)   >= eta(lambda_1)   >= ... >= eta(lambda_{M-1})
    Together with dt_plus >= 0, this provably guarantees Switch(s; lambda_hi) => Switch(s; lambda_lo) for ALL s!
    """
    ord_lams = sorted(float(l) for l in lambdas)
    # Unified candidate grids across all lambdas so the monotone envelope constraint is exact
    all_adv_min = float(np.min(oof_dr - ord_lams[-1] * oof_dt_plus)) - 0.05
    all_adv_max = float(np.max(oof_dr)) + 0.05
    sentinel_tau = all_adv_max + 1.0
    tau_grid = np.unique(np.concatenate([np.linspace(all_adv_min, all_adv_max, 55), [sentinel_tau]]))
    eta_grid = np.unique(np.concatenate([np.linspace(0.05, 0.55, 11), [1.0]]))

    n_t = len(tau_grid)
    n_e = len(eta_grid)

    # Precompute feasible OOF utilities U[m, ti, ei] for every (lambda_m, tau_ti, eta_ei)
    neg_inf = -1e18
    util_tables: list[np.ndarray] = []
    metric_tables: list[dict[tuple[int, int], dict[str, float]]] = []

    for lam in ord_lams:
        adv = oof_dr - lam * oof_dt_plus
        dj = (r_s2 - lam * t_s2) - (r_s1 - lam * t_s1)
        U = np.full((n_t, n_e), neg_inf, dtype=np.float64)
        mt: dict[tuple[int, int], dict[str, float]] = {}
        for ei, eta in enumerate(eta_grid):
            hm_ok = oof_harm <= float(eta)
            for ti, tau in enumerate(tau_grid):
                sw = (adv > float(tau)) & hm_ok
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
                        "proj_harm_pct": round(proj_harm_pct, 3),
                        "proj_interv": round(proj_int, 2),
                        "proj_interv_pct": round(proj_int_pct, 3),
                    }
        util_tables.append(U)
        metric_tables.append(mt)

    # Dynamic programming over m = 0..M-1 enforcing ti_m >= ti_{m-1} AND ei_m <= ei_{m-1}
    m_cnt = len(ord_lams)
    dp = np.full((m_cnt, n_t, n_e), neg_inf, dtype=np.float64)
    back = np.full((m_cnt, n_t, n_e, 2), -1, dtype=np.int32)
    dp[0] = util_tables[0]

    for m in range(1, m_cnt):
        # Compute 2D prefix-over-ti / suffix-over-ei argmax of dp[m-1]
        best_val = np.full((n_t, n_e), neg_inf, dtype=np.float64)
        best_pos = np.full((n_t, n_e, 2), -1, dtype=np.int32)
        for ti in range(n_t):
            for ei in range(n_e - 1, -1, -1):
                cur_v = dp[m - 1, ti, ei]
                cur_p = (ti, ei)
                if ti > 0 and best_val[ti - 1, ei] > cur_v:
                    cur_v = best_val[ti - 1, ei]
                    cur_p = (int(best_pos[ti - 1, ei, 0]), int(best_pos[ti - 1, ei, 1]))
                if ei + 1 < n_e and best_val[ti, ei + 1] > cur_v:
                    cur_v = best_val[ti, ei + 1]
                    cur_p = (int(best_pos[ti, ei + 1, 0]), int(best_pos[ti, ei + 1, 1]))
                best_val[ti, ei] = cur_v
                best_pos[ti, ei, 0], best_pos[ti, ei, 1] = cur_p

        valid_cur = util_tables[m] > (neg_inf * 0.5)
        valid_prev = best_val > (neg_inf * 0.5)
        mask = valid_cur & valid_prev
        dp[m, mask] = util_tables[m][mask] + best_val[mask]
        back[m, mask] = best_pos[mask]

    # Backtrack optimal globally monotone trajectory (tau_m, eta_m)
    flat_idx = int(np.argmax(dp[m_cnt - 1]))
    ti_cur, ei_cur = divmod(flat_idx, n_e)
    chosen_idx: list[tuple[int, int]] = [(ti_cur, ei_cur)]
    for m in range(m_cnt - 1, 0, -1):
        pt, pe = int(back[m, ti_cur, ei_cur, 0]), int(back[m, ti_cur, ei_cur, 1])
        ti_cur, ei_cur = pt, pe
        chosen_idx.append((ti_cur, ei_cur))
    chosen_idx.reverse()

    params_map: dict[float, dict[str, float]] = {}
    oof_metrics: dict[float, dict[str, float]] = {}
    for m, (ti, ei) in enumerate(chosen_idx):
        lam = round(ord_lams[m], 6)
        params_map[lam] = {"tau": float(tau_grid[ti]), "eta": float(eta_grid[ei])}
        oof_metrics[lam] = metric_tables[m][(ti, ei)]

    return params_map, oof_metrics


class EndogenousStateForkingRouter:
    """Unified 5-fold Platt+Isotonic Calibrated Endogenous Router with Provably Monotone Lambda Envelopes."""

    def __init__(
        self,
        fold_models: list[_CalibratedRouterFold],
        params_by_lambda: dict[float, dict[str, float]],
        *,
        default_lambda: float = 0.0003,
        oof_summary: dict[str, Any] | None = None,
    ) -> None:
        self.fold_models = fold_models
        self.params_by_lambda = {round(float(k), 6): {"tau": float(v["tau"]), "eta": float(v["eta"])} for k, v in params_by_lambda.items()}
        self.default_lambda = float(default_lambda)
        self.oof_summary = oof_summary or {}
        # Enforce monotone invariant on construction
        ks = sorted(self.params_by_lambda.keys())
        for a, b in zip(ks[:-1], ks[1:]):
            assert self.params_by_lambda[a]["tau"] <= self.params_by_lambda[b]["tau"] + 1e-9, "tau_0(lambda) must be non-decreasing!"
            assert self.params_by_lambda[a]["eta"] >= self.params_by_lambda[b]["eta"] - 1e-9, "eta(lambda) must be non-increasing!"

    @classmethod
    def fit_from_dataset(
        cls,
        data: dict[str, np.ndarray],
        *,
        total_episodes: int,
        total_normal: int,
        use_hidden: bool = True,
        hyperparams: dict[str, Any] | None = None,
    ) -> "EndogenousStateForkingRouter":
        hp = (hyperparams or load_shared_hyperparams())["router"]
        n_folds = int(hp["n_folds"])
        pca_dim = int(hp["pca_dim"])
        reg_c = float(hp["reg_c"])
        dt_alpha = float(hp["dt_ridge_alpha"])
        platt_w = float(hp["platt_weight"])
        iso_w = float(hp["isotonic_weight"])
        headline_lam = float(hp["headline_lambda"])
        lambdas = tuple(float(x) for x in hp["pareto_lambdas"])
        max_harm_pct = float(hp["max_oof_harm_pct"])
        max_interv_pct = float(hp["max_oof_interv_pct"])
        seed = int(hp["seed"])

        r_s1, r_s2 = data["r_s1"], data["r_s2"]
        t_s1, t_s2, w = data["t_s1"], data["t_s2"], data["sample_weight"]
        n = len(r_s1)
        strat_y = ((r_s1 > 0.5).astype(int) * 2 + (r_s2 > 0.5).astype(int))
        min_cls = int(min(np.bincount(strat_y)[np.bincount(strat_y) > 0]))
        k_eff = max(2, min(n_folds, min_cls))
        skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=seed)

        oof_dr = np.zeros(n, dtype=np.float64)
        oof_dt = np.zeros(n, dtype=np.float64)
        oof_hm = np.zeros(n, dtype=np.float64)
        fold_models: list[_CalibratedRouterFold] = []
        for fi, (tr_i, va_i) in enumerate(skf.split(np.zeros(n), strat_y)):
            fm = _CalibratedRouterFold(
                reg_c=reg_c, dt_alpha=dt_alpha, pca_dim=pca_dim, use_hidden=use_hidden,
                platt_w=platt_w, iso_w=iso_w, seed=seed + fi,
            ).fit(data, tr_i)
            dr_v, dt_v, hm_v = fm.predict_components(data, va_i)
            oof_dr[va_i], oof_dt[va_i], oof_hm[va_i] = dr_v, dt_v, hm_v
            fold_models.append(fm)

        pmap, oof_m = calibrate_monotone_threshold_envelope(
            oof_dr, oof_dt, oof_hm, r_s1, r_s2, t_s1, t_s2, w,
            lambdas=lambdas,
            total_episodes=total_episodes,
            total_normal=total_normal,
            max_harm_pct=max_harm_pct,
            max_interv_pct=max_interv_pct,
        )
        return cls(
            fold_models,
            pmap,
            default_lambda=headline_lam,
            oof_summary={"oof_by_lambda": {str(k): v for k, v in oof_m.items()}, "params_by_lambda": {str(k): v for k, v in pmap.items()}},
        )

    def params_for_lambda(self, lam: float) -> tuple[float, float]:
        lval = round(float(lam), 6)
        if lval in self.params_by_lambda:
            p = self.params_by_lambda[lval]
            return p["tau"], p["eta"]
        keys = sorted(self.params_by_lambda.keys())
        if lval <= keys[0]:
            p = self.params_by_lambda[keys[0]]
            return p["tau"], p["eta"]
        if lval >= keys[-1]:
            p = self.params_by_lambda[keys[-1]]
            return p["tau"], p["eta"]
        for a, b in zip(keys[:-1], keys[1:]):
            if a <= lval <= b:
                frac = (lval - a) / max(1e-9, b - a)
                pa, pb = self.params_by_lambda[a], self.params_by_lambda[b]
                return (
                    float((1.0 - frac) * pa["tau"] + frac * pb["tau"]),
                    float((1.0 - frac) * pa["eta"] + frac * pb["eta"]),
                )
        p = self.params_by_lambda[keys[-1]]
        return p["tau"], p["eta"]

    def predict_components_batch(self, data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        drs, dts, hms = [], [], []
        for m in self.fold_models:
            dr, dt, hm = m.predict_components(data)
            drs.append(dr)
            dts.append(dt)
            hms.append(hm)
        return (
            np.mean(np.stack(drs, axis=0), axis=0),
            np.mean(np.stack(dts, axis=0), axis=0),
            np.mean(np.stack(hms, axis=0), axis=0),
        )

    def decide_batch(self, data: dict[str, np.ndarray], *, lam: float | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        use_lam = self.default_lambda if lam is None else float(lam)
        dr, dt_plus, hm = self.predict_components_batch(data)
        adv = dr - use_lam * dt_plus
        tau, eta = self.params_for_lambda(use_lam)
        sw = (adv > tau) & (hm <= eta)
        return sw, adv, dr, dt_plus
