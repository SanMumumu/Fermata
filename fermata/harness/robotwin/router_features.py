"""Reusable EndogenousModeRouter classes (shared by the router training and evaluation entry points for clean pickling)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler


class EndogenousFeaturePipeline:
    """Leak-free feature transform: StandardScaler + PCA on [h_first, h_mean], concatenated with public kinematics."""

    def __init__(self, *, use_hidden: bool = True, pca_dim: int = 32, seed: int = 42) -> None:
        self.use_hidden = bool(use_hidden)
        self.pca_dim = int(pca_dim)
        self.seed = int(seed)
        self.h_scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.x_scaler = StandardScaler()

    def _concat_public(self, h_std: np.ndarray, kin_19: np.ndarray, trig_3: np.ndarray, chunk_8: np.ndarray) -> np.ndarray:
        if self.use_hidden:
            return np.concatenate([h_std.reshape(-1, 1), kin_19, trig_3, chunk_8], axis=1).astype(np.float32)
        return np.concatenate([kin_19, trig_3, chunk_8], axis=1).astype(np.float32)

    def fit_transform(
        self, h_first: np.ndarray, h_mean: np.ndarray, h_std: np.ndarray, kin_19: np.ndarray, trig_3: np.ndarray, chunk_8: np.ndarray
    ) -> np.ndarray:
        pub = self._concat_public(h_std, kin_19, trig_3, chunk_8)
        if self.use_hidden:
            h_cat = np.concatenate([h_first, h_mean], axis=1).astype(np.float32)
            self.h_scaler = StandardScaler()
            h_z = self.h_scaler.fit_transform(h_cat)
            k = min(self.pca_dim, h_z.shape[0] - 1, h_z.shape[1])
            self.pca = PCA(n_components=k, random_state=self.seed)
            h_p = self.pca.fit_transform(h_z).astype(np.float32)
            feat = np.concatenate([h_p, pub], axis=1)
        else:
            feat = pub
        return self.x_scaler.fit_transform(feat).astype(np.float32)

    def transform(
        self, h_first: np.ndarray, h_mean: np.ndarray, h_std: np.ndarray, kin_19: np.ndarray, trig_3: np.ndarray, chunk_8: np.ndarray
    ) -> np.ndarray:
        pub = self._concat_public(h_std, kin_19, trig_3, chunk_8)
        if self.use_hidden:
            assert self.h_scaler is not None and self.pca is not None
            h_cat = np.concatenate([h_first, h_mean], axis=1).astype(np.float32)
            h_p = self.pca.transform(self.h_scaler.transform(h_cat)).astype(np.float32)
            feat = np.concatenate([h_p, pub], axis=1)
        else:
            feat = pub
        return self.x_scaler.transform(feat).astype(np.float32)


class FoldAdvantageModel:
    """Single-fold advantage scorer returning scalar switch advantage score (higher = switch to System 2)."""

    def __init__(self, family: str, reg_c: float = 0.1, pca_dim: int = 32, use_hidden: bool = True, lambda_sec: float = 0.002, seed: int = 42) -> None:
        self.family = family
        self.reg_c = float(reg_c)
        self.pca_dim = int(pca_dim)
        self.use_hidden = bool(use_hidden)
        self.lambda_sec = float(lambda_sec)
        self.seed = int(seed)
        self.pipe = EndogenousFeaturePipeline(use_hidden=use_hidden, pca_dim=pca_dim, seed=seed)
        self.models: dict[str, Any] = {}

    def fit(self, data: dict[str, np.ndarray], idx: np.ndarray) -> "FoldAdvantageModel":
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
        dt = (data["t_s2"][idx] - data["t_s1"][idx]).astype(np.float32)
        w = data["sample_weight"][idx].astype(np.float64)
        dj = (data["r_s2"][idx] - self.lambda_sec * data["t_s2"][idx]) - (data["r_s1"][idx] - self.lambda_sec * data["t_s1"][idx])

        if self.family == "dual_head_linear":
            m_s2 = LogisticRegression(C=self.reg_c, max_iter=1000, random_state=self.seed)
            m_s1 = LogisticRegression(C=self.reg_c, max_iter=1000, random_state=self.seed)
            m_dt = Ridge(alpha=1.0 / max(1e-4, self.reg_c), random_state=self.seed)
            m_s2.fit(X, r_s2, sample_weight=w)
            m_s1.fit(X, r_s1, sample_weight=w)
            m_dt.fit(X, dt, sample_weight=w)
            self.models = {"m_s2": m_s2, "m_s1": m_s1, "m_dt": m_dt}
        elif self.family == "direct_pos_adv_linear":
            y_pos = (dj > 0.0).astype(int)
            sw = w * (0.25 + np.abs(dj))
            m_pos = LogisticRegression(C=self.reg_c, max_iter=1000, random_state=self.seed)
            m_pos.fit(X, y_pos, sample_weight=sw)
            self.models = {"m_pos": m_pos}
        elif self.family == "direct_ridge_dj":
            m_dj = Ridge(alpha=1.0 / max(1e-4, self.reg_c), random_state=self.seed)
            m_dj.fit(X, dj, sample_weight=w)
            self.models = {"m_dj": m_dj}
        elif self.family == "mlp_dual_head":
            m_s2 = MLPClassifier(hidden_layer_sizes=(64,), alpha=self.reg_c, max_iter=400, early_stopping=False, random_state=self.seed)
            m_s1 = MLPClassifier(hidden_layer_sizes=(64,), alpha=self.reg_c, max_iter=400, early_stopping=False, random_state=self.seed)
            m_dt = MLPRegressor(hidden_layer_sizes=(64,), alpha=self.reg_c, max_iter=400, early_stopping=False, random_state=self.seed)
            m_s2.fit(X, r_s2)
            m_s1.fit(X, r_s1)
            m_dt.fit(X, dt)
            self.models = {"m_s2": m_s2, "m_s1": m_s1, "m_dt": m_dt}
        else:
            raise ValueError(f"Unknown family: {self.family}")
        return self

    def score(self, data: dict[str, np.ndarray], idx: np.ndarray | None = None) -> np.ndarray:
        sl = slice(None) if idx is None else idx
        X = self.pipe.transform(
            data["h_first"][sl],
            data["h_mean"][sl],
            data["h_std_norm"][sl],
            data["kin_19"][sl],
            data["trig_3"][sl],
            data["chunk_8"][sl],
        )
        if self.family in ("dual_head_linear", "mlp_dual_head"):
            p_s2 = self.models["m_s2"].predict_proba(X)[:, 1]
            p_s1 = self.models["m_s1"].predict_proba(X)[:, 1]
            dt = self.models["m_dt"].predict(X)
            return (p_s2 - p_s1 - self.lambda_sec * dt).astype(np.float64)
        elif self.family == "direct_pos_adv_linear":
            return self.models["m_pos"].predict_proba(X)[:, 1].astype(np.float64)
        elif self.family == "direct_ridge_dj":
            return self.models["m_dj"].predict(X).astype(np.float64)
        raise ValueError(self.family)


class EndogenousModeRouter:
    """Frozen 5-fold bagged Endogenous State-Forking Mode Router deployed in Stage D3."""

    def __init__(self, fold_models: list[FoldAdvantageModel], threshold: float, metadata: dict[str, Any]) -> None:
        self.fold_models = fold_models
        self.threshold = float(threshold)
        self.metadata = metadata

    def score_batch(self, data: dict[str, np.ndarray]) -> np.ndarray:
        preds = [m.score(data) for m in self.fold_models]
        return np.mean(np.stack(preds, axis=0), axis=0)

    def predict_one(
        self, h_first: np.ndarray, h_mean: np.ndarray, h_std_norm: float, kin_19: np.ndarray, trig_3: np.ndarray, chunk_8: np.ndarray
    ) -> tuple[bool, float]:
        batch = {
            "h_first": np.asarray(h_first, dtype=np.float32).reshape(1, 2560),
            "h_mean": np.asarray(h_mean, dtype=np.float32).reshape(1, 2560),
            "h_std_norm": np.asarray([h_std_norm], dtype=np.float32),
            "kin_19": np.asarray(kin_19, dtype=np.float32).reshape(1, 19),
            "trig_3": np.asarray(trig_3, dtype=np.float32).reshape(1, 3),
            "chunk_8": np.asarray(chunk_8, dtype=np.float32).reshape(1, 8),
        }
        sc = float(self.score_batch(batch)[0])
        return bool(sc >= self.threshold), sc
