"""CalibratedModeRouter: Probability-Calibrated (Platt + Isotonic) Dual-Head Endogenous Meta-Reasoning Router.

Combines zero-re-encoding Qwen3-VL last-layer action_queries PCA + 19D core monitor kinematics + 3D trigger reason
+ 8D predicted chunk kinematics to predict four calibrated quantities:
  1. P_hat(R_S1 = 1 | s_t)     -- False-alarm probability (Platt + Isotonic 50/50 blend)
  2. P_hat(R_S2 = 1 | s_t)     -- M** recovery success probability (Platt + Isotonic 50/50 blend)
  3. P_hat(Harm = 1 | s_t)     -- Direct normal-harm risk P(R_S1=1, R_S2=0 | s_t) (Platt + Isotonic blend)
  4. Delta_T_hat(s_t)          -- Expected wall-clock overhead E[T_S2 - T_S1 | s_t] (Ridge)

Decision rule at operating point lambda:
    Switch(s_t; lambda) = 1[ (Delta_R_hat(s_t) - lambda * Delta_T_hat(s_t) > tau_0(lambda))
                             AND (P_hat(Harm | s_t) <= eta(lambda)) ]
where (tau_0(lambda), eta(lambda)) are selected strictly out-of-fold on train-split 5-fold CV:
  - Headline operating point (lambda* = 0.0003): maximizes OOF net success gain under
    OOF Normal Harm <= 0.5% and OOF Intervention Rate <= 13.0%.
  - Full Pareto curve across lambda in {0.0, 0.0003, 0.001, 0.002, 0.003}.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge

from fermata.harness.robotwin.router_features import EndogenousFeaturePipeline


def _fit_blended_calibrated(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_c: float, seed: int) -> dict[str, Any]:
    """Fit Platt (sigmoid) + Isotonic calibrated logistic classifiers (falls back gracefully if minority < 3)."""
    pos = int(np.sum(y > 0))
    neg = int(len(y) - pos)
    if pos == 0 or neg == 0:
        return {"const": float(pos / max(1, len(y)))}
    cv_k = min(3, pos, neg)
    if cv_k < 2:
        lr = LogisticRegression(C=reg_c, max_iter=1000, random_state=seed)
        lr.fit(X, y, sample_weight=w)
        return {"raw": lr}
    platt = CalibratedClassifierCV(
        LogisticRegression(C=reg_c, max_iter=1000, random_state=seed), method="sigmoid", cv=cv_k
    )
    iso = CalibratedClassifierCV(
        LogisticRegression(C=reg_c, max_iter=1000, random_state=seed), method="isotonic", cv=cv_k
    )
    platt.fit(X, y, sample_weight=w)
    iso.fit(X, y, sample_weight=w)
    return {"platt": platt, "iso": iso}


def _predict_blended_calibrated(bundle: dict[str, Any], X: np.ndarray) -> np.ndarray:
    if "const" in bundle:
        return np.full(len(X), bundle["const"], dtype=np.float64)
    if "raw" in bundle:
        return bundle["raw"].predict_proba(X)[:, 1].astype(np.float64)
    p1 = bundle["platt"].predict_proba(X)[:, 1].astype(np.float64)
    p2 = bundle["iso"].predict_proba(X)[:, 1].astype(np.float64)
    return 0.55 * p1 + 0.45 * p2


class CalibratedMetaRouterFold:
    """Single-fold calibrated estimator returning (delta_r_hat, delta_t_hat, harm_prob_hat)."""

    def __init__(
        self,
        *,
        reg_c: float = 0.15,
        dt_alpha: float = 20.0,
        pca_dim: int = 24,
        use_hidden: bool = True,
        seed: int = 42,
    ) -> None:
        self.reg_c = float(reg_c)
        self.dt_alpha = float(dt_alpha)
        self.pca_dim = int(pca_dim)
        self.use_hidden = bool(use_hidden)
        self.seed = int(seed)
        self.pipe = EndogenousFeaturePipeline(use_hidden=use_hidden, pca_dim=pca_dim, seed=seed)
        self.b_s1: dict[str, Any] = {}
        self.b_s2: dict[str, Any] = {}
        self.b_harm: dict[str, Any] = {}
        self.m_dt: Ridge | None = None

    def fit(self, data: dict[str, np.ndarray], idx: np.ndarray) -> "CalibratedMetaRouterFold":
        X = self.pipe.fit_transform(
            data["h_first"][idx],
            data["h_mean"][idx],
            data["h_std_norm"][idx],
            data["kin_19"][idx],
            data["trig_3"][idx],
            data["chunk_8"][idx],
        )
        r_s1 = (data["r_s1"][idx] > 0.5).astype(int)
        r_s2 = (data["r_s2"][idx] > 0.5).astype(int)
        y_harm = ((data["r_s1"][idx] > 0.5) & (data["r_s2"][idx] < 0.5)).astype(int)
        dt = (data["t_s2"][idx] - data["t_s1"][idx]).astype(np.float32)
        w = data["sample_weight"][idx].astype(np.float64)

        self.b_s1 = _fit_blended_calibrated(X, r_s1, w, self.reg_c, self.seed)
        self.b_s2 = _fit_blended_calibrated(X, r_s2, w, self.reg_c, self.seed + 13)
        self.b_harm = _fit_blended_calibrated(X, y_harm, w, self.reg_c, self.seed + 29)
        self.m_dt = Ridge(alpha=self.dt_alpha, random_state=self.seed)
        self.m_dt.fit(X, dt, sample_weight=w)
        return self

    def predict_components(
        self, data: dict[str, np.ndarray], idx: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.m_dt is not None
        sl = slice(None) if idx is None else idx
        X = self.pipe.transform(
            data["h_first"][sl],
            data["h_mean"][sl],
            data["h_std_norm"][sl],
            data["kin_19"][sl],
            data["trig_3"][sl],
            data["chunk_8"][sl],
        )
        p_s1 = _predict_blended_calibrated(self.b_s1, X)
        p_s2 = _predict_blended_calibrated(self.b_s2, X)
        p_harm = _predict_blended_calibrated(self.b_harm, X)
        dr = (p_s2 - p_s1).astype(np.float64)
        dt = np.clip(self.m_dt.predict(X), -40.0, 400.0).astype(np.float64)
        return dr, dt, p_harm


class CalibratedModeRouter:
    """5-fold bagged Probability-Calibrated (Platt + Isotonic) Dual-Head Meta-Reasoning Router."""

    def __init__(
        self,
        fold_models: list[CalibratedMetaRouterFold],
        params_by_lambda: dict[float, dict[str, float]],
        *,
        default_lambda: float = 0.0003,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.fold_models = fold_models
        self.params_by_lambda = {round(float(k), 6): {"tau": float(v["tau"]), "eta": float(v["eta"])} for k, v in params_by_lambda.items()}
        self.default_lambda = float(default_lambda)
        self.metadata = metadata or {}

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
        drs, dts, harms = [], [], []
        for m in self.fold_models:
            dr, dt, hm = m.predict_components(data)
            drs.append(dr)
            dts.append(dt)
            harms.append(hm)
        return (
            np.mean(np.stack(drs, axis=0), axis=0),
            np.mean(np.stack(dts, axis=0), axis=0),
            np.mean(np.stack(harms, axis=0), axis=0),
        )

    def predict_one(
        self,
        h_first: np.ndarray,
        h_mean: np.ndarray,
        h_std_norm: float,
        kin_19: np.ndarray,
        trig_3: np.ndarray,
        chunk_8: np.ndarray,
        *,
        lam: float | None = None,
    ) -> tuple[bool, float, float, float, float]:
        use_lam = self.default_lambda if lam is None else float(lam)
        batch = {
            "h_first": np.asarray(h_first, dtype=np.float32).reshape(1, 2560),
            "h_mean": np.asarray(h_mean, dtype=np.float32).reshape(1, 2560),
            "h_std_norm": np.asarray([h_std_norm], dtype=np.float32),
            "kin_19": np.asarray(kin_19, dtype=np.float32).reshape(1, 19),
            "trig_3": np.asarray(trig_3, dtype=np.float32).reshape(1, 3),
            "chunk_8": np.asarray(chunk_8, dtype=np.float32).reshape(1, 8),
        }
        dr_a, dt_a, hm_a = self.predict_components_batch(batch)
        dr, dt, hm = float(dr_a[0]), float(dt_a[0]), float(hm_a[0])
        adv = dr - use_lam * dt
        tau, eta = self.params_for_lambda(use_lam)
        return bool((adv > tau) and (hm <= eta)), adv, dr, dt, hm
