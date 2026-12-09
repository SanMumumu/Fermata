"""Dual-mode policy client, failure monitor and router glue shared by all benchmarks."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from benchmarks.common.adapter import PublicObservation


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


def env_embodiment_id(env: Any) -> str:
    """Embodiment id declared by a :class:`SimEnvAdapter`; raises instead of guessing."""
    emb_id = getattr(env, "embodiment_id", None)
    if not emb_id:
        raise ValueError(f"{type(env).__name__} does not declare `embodiment_id`")
    return str(emb_id)


class KinematicFailureMonitor:
    """Unified public kinematic failure monitor backed by `fermata.core.monitor.UniversalKinematicMonitor`.

    Only public proprioception is used (`qpos`, end-effector xyz, normalized gripper aperture).
    Works seamlessly for both single-arm (e.g. Franka LIBERO) and bimanual (ALOHA / ARX-X5) robots.
    """

    def __init__(self, step_limit: int, *, embodiment: str | Any, **monitor_kwargs: Any) -> None:
        from fermata.core.monitor import UniversalKinematicMonitor
        from fermata.embodiment import EmbodimentConfig, load_embodiment_config, load_shared_hyperparams

        if embodiment is None or embodiment == "":
            raise ValueError("KinematicFailureMonitor needs an explicit embodiment (e.g. 'franka_libero'); "
                             "silent fallback to a bimanual embodiment is not allowed")
        self.embodiment = embodiment if isinstance(embodiment, EmbodimentConfig) else load_embodiment_config(embodiment)
        hp = load_shared_hyperparams()
        mon_hp = dict(hp["monitor"])
        for k, v in monitor_kwargs.items():
            if k in mon_hp:
                mon_hp[k] = v
        hp_copy = dict(hp)
        hp_copy["monitor"] = mon_hp
        self.impl = UniversalKinematicMonitor(self.embodiment, step_limit=step_limit, hyperparams=hp_copy)

    @classmethod
    def for_env(cls, env: Any, step_limit: int, **monitor_kwargs: Any) -> "KinematicFailureMonitor":
        """Bind the monitor to the adapter's declared embodiment (``env.embodiment_id``)."""
        return cls(step_limit, embodiment=env_embodiment_id(env), **monitor_kwargs)

    @property
    def embodiment_id(self) -> str:
        return self.embodiment.embodiment_id

    @property
    def proprio_dim(self) -> int:
        """Public proprioception width: arm joints + one gripper aperture per arm."""
        return int(self.embodiment.dof_total)

    def _arm_map(self, values: dict[str, Any], what: str) -> dict[str, Any]:
        arms = self.embodiment.arms
        keys = list(values)
        if len(keys) != len(arms):
            raise ValueError(f"{self.embodiment.embodiment_id} has {len(arms)} arm(s) {arms} but the observation "
                             f"provides {what} for {len(keys)}: {keys}; refusing to duplicate or drop arms")
        if all(a in values for a in arms):
            return {a: values[a] for a in arms}
        return {a: values[k] for a, k in zip(arms, keys)}

    def _update_one(self, qpos, ee, gripper, chunk=None) -> dict[str, Any]:
        q = np.asarray(qpos, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.proprio_dim:
            raise ValueError(f"{self.embodiment.embodiment_id} expects {self.proprio_dim}-D public qpos, got {q.shape[0]}")
        ee_map = {a: np.asarray(v, dtype=np.float32) for a, v in self._arm_map(dict(ee), "end-effector").items()}
        ap_map = {a: float(v) for a, v in self._arm_map(dict(gripper), "gripper").items()}
        return self.impl.update(q, ee_map, ap_map, new_chunk=chunk)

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

    The JSON head is produced by ``python -m fermata.router.selector`` /
    ``fermata.router.online_router_rl`` and holds ``w`` (list), ``b`` (float),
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
