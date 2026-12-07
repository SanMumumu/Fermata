"""Dual-mode policy client, failure monitor and router glue shared by all benchmarks."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from benchmarks.common.adapter import PublicObservation

if TYPE_CHECKING:
    from rua_unified.embodiment import EmbodimentConfig


class DualModePolicy(Protocol):
    """One backbone, two modes.

    ``act``   -- ACT mode: Code-LoRA adapter disabled (``disable_adapter()``), returns an action chunk.
    ``agent`` -- Agent mode: same backbone with Code LoRA enabled, returns a harness decision dict.
    """

    def act(self, obs: PublicObservation) -> np.ndarray: ...

    def agent(self, obs: PublicObservation, signal: dict[str, Any]) -> dict[str, Any]: ...

    def close(self) -> None: ...


def load_policy(spec: str, **kwargs: Any) -> DualModePolicy:
    """Instantiate a policy from ``module.path:factory`` (factory receives CLI kwargs)."""
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"Policy spec must look like 'package.module:factory', got {spec!r}")
    return getattr(importlib.import_module(module), name)(**kwargs)


class KinematicFailureMonitor:
    """Unified public kinematic failure monitor backed by `rua_unified.core.monitor.UniversalKinematicMonitor`.

    Only public proprioception is used (`qpos`, end-effector xyz, normalized gripper aperture).
    Works seamlessly for both single-arm (e.g. Franka LIBERO) and bimanual (ALOHA / ARX-X5) robots.
    """

    def __init__(self, step_limit: int, *, embodiment: str | EmbodimentConfig | None = None,
                 **monitor_kwargs: Any) -> None:
        from rua_unified.core.monitor import UniversalKinematicMonitor
        from rua_unified.embodiment import EmbodimentConfig, load_embodiment_config, load_shared_hyperparams

        self.embodiment = (
            embodiment if isinstance(embodiment, EmbodimentConfig)
            else load_embodiment_config(embodiment or "aloha_robotwin")
        )
        hp = load_shared_hyperparams()
        mon_hp = dict(hp["monitor"])
        for k, v in monitor_kwargs.items():
            if k in mon_hp:
                mon_hp[k] = v
        hp_copy = dict(hp)
        hp_copy["monitor"] = mon_hp
        self.impl = UniversalKinematicMonitor(self.embodiment, step_limit=step_limit, hyperparams=hp_copy)

    def _update_one(self, qpos, ee, gripper, chunk=None) -> dict[str, Any]:
        ee_keys = list(ee)
        arms = self.embodiment.arms
        ee_map: dict[str, np.ndarray] = {}
        ap_map: dict[str, float] = {}
        for i, arm in enumerate(arms):
            src_k = arm if arm in ee else (ee_keys[i] if i < len(ee_keys) else ee_keys[0])
            ee_map[arm] = np.asarray(ee[src_k], dtype=np.float32)
            ap_map[arm] = float(gripper.get(arm, gripper.get(src_k, 1.0)))
        return self.impl.update(np.asarray(qpos, dtype=np.float32), ee_map, ap_map, new_chunk=chunk)

    def update(self, obs: PublicObservation, chunk: np.ndarray | None = None) -> dict[str, Any]:
        """Update with every executed control step (``obs.extra['substeps']``) when available."""
        subs = obs.extra.get("substeps") or [(obs.qpos, obs.ee_xyz_m, obs.gripper)]
        out: dict[str, Any] = {"triggered": False, "reason": None}
        for i, (q, ee, grip) in enumerate(subs):
            out = self._update_one(q, ee, grip, chunk if i == 0 else None)
            if out["triggered"]:
                break
        return out

    def features(self) -> np.ndarray:
        return np.asarray(self.impl.feature_vector(), dtype=np.float32)


class LinearStateForkingRouter:
    """Pre-dispatch router: predicts the Agent-minus-ACT advantage from public monitor features.

    The JSON head is produced by ``python -m rua_dualmode.router.selector`` /
    ``rua_dualmode.router.online_router_rl`` and holds ``w`` (list), ``b`` (float),
    optional ``mean``/``std`` normalisers and a decision ``threshold``.
    """

    def __init__(self, head: dict[str, Any]) -> None:
        self.w = np.asarray(head["w"], dtype=np.float64)
        self.b = float(head.get("b", 0.0))
        self.mean = np.asarray(head.get("mean", np.zeros_like(self.w)), dtype=np.float64)
        self.std = np.asarray(head.get("std", np.ones_like(self.w)), dtype=np.float64)
        self.threshold = float(head.get("threshold", 0.0))

    @classmethod
    def load(cls, path: str | Path | None) -> "LinearStateForkingRouter | None":
        return None if path is None else cls(json.loads(Path(path).read_text()))

    def advantage(self, features: np.ndarray) -> float:
        x = np.zeros_like(self.w)
        f = np.asarray(features, dtype=np.float64).reshape(-1)
        x[: min(x.size, f.size)] = f[: x.size]
        return float(((x - self.mean) / np.where(self.std == 0, 1.0, self.std)) @ self.w + self.b)

    def choose_agent(self, features: np.ndarray) -> bool:
        return self.advantage(features) > self.threshold
