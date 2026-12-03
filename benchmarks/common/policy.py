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


class KinematicFailureMonitor:
    """Wraps :class:`rua_dualmode.monitor.kinematic.GenericKinematicMonitorV21` for any arm count.

    Only proprioception is used. Single-arm robots are padded to the 14-D bimanual layout the
    monitor was designed for, with the missing arm frozen (zero velocity, never triggers).
    """

    def __init__(self, step_limit: int, **monitor_kwargs: Any) -> None:
        from rua_dualmode.monitor.kinematic import GenericKinematicMonitorV21

        self.impl = GenericKinematicMonitorV21(step_limit=step_limit, **monitor_kwargs)

    @staticmethod
    def _to14(qpos: np.ndarray, gripper: dict[str, float], arms: list[str]) -> np.ndarray:
        """Map robot qpos to the monitor layout [arm0 j0..j5, grip0, arm1 j0..j5, grip1]."""
        q = np.asarray(qpos, dtype=np.float32).reshape(-1)
        if len(arms) > 1 and q.size == 14:
            return q
        q14 = np.zeros(14, dtype=np.float32)
        q14[: min(6, q.size)] = q[:6]
        q14[6] = float(gripper.get(arms[0], q[-1] if q.size else 0.0))
        return q14

    def _update_one(self, qpos, ee, gripper, chunk=None) -> dict[str, Any]:
        arms = list(ee)
        left = np.asarray(ee[arms[0]], dtype=np.float32)
        right = np.asarray(ee[arms[1]], dtype=np.float32) if len(arms) > 1 else np.zeros(3, np.float32)
        new_chunk = None
        if chunk is not None:
            c = np.asarray(chunk, dtype=np.float32)
            if c.ndim == 2 and c.shape[1] == 14:
                new_chunk = c
            elif c.ndim == 2:
                new_chunk = np.zeros((c.shape[0], 14), dtype=np.float32)
                new_chunk[:, : min(6, c.shape[1])] = c[:, :6]
                new_chunk[:, 6] = c[:, -1]
        return self.impl.update(self._to14(qpos, gripper, arms), left, right, new_chunk=new_chunk)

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
