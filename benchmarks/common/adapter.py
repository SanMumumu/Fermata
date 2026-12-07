"""Simulator-agnostic environment adapter used by every benchmark entry point.

A benchmark only has to implement :class:`SimEnvAdapter` to run both standard experiments:

* Experiment 1 -- same-state failure-cut five-branch counterfactual evaluation
  (:mod:`benchmarks.common.counterfactual`).
* Experiment 2 -- single-model dual-mode end-to-end closed-loop evaluation
  (:mod:`benchmarks.common.closed_loop`).

Zero-privilege contract
-----------------------
:meth:`public_observation` must only expose what a real robot would see: RGB images, the
language instruction and proprioception (joint positions, gripper apertures, end-effector
poses).  Simulator object poses, contacts, rewards and task stages are **never** passed to
the policy, the monitor or the router.  :meth:`success` is used for scoring only.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from rua_unified.embodiment import EmbodimentConfig


@dataclass
class PublicObservation:
    """Everything the dual-mode policy is allowed to see at one control step."""

    images: dict[str, np.ndarray]           # camera name -> HxWx3 uint8
    instruction: str
    qpos: np.ndarray                         # arm joints + gripper(s), robot order
    ee_xyz_m: dict[str, np.ndarray]          # arm name -> (3,) end-effector position
    gripper: dict[str, float] = field(default_factory=dict)  # arm name -> normalised aperture
    step: int = 0
    extra: dict[str, Any] = field(default_factory=dict)       # public extras (camera intrinsics ...)


class SimEnvAdapter(abc.ABC):
    """Minimal interface between a simulator and the RUA dual-mode stack."""

    #: Hardware configuration for the kinematic monitor, when provided by the adapter.
    embodiment: EmbodimentConfig | None = None
    #: arm names in robot order, e.g. ("left", "right") for RoboTwin or ("arm",) for LIBERO.
    arms: tuple[str, ...] = ("arm",)
    #: control steps consumed by one ACT chunk (used for budgets).
    chunk_steps: int = 8

    # ---------------- episode control ----------------
    @abc.abstractmethod
    def task_names(self) -> list[str]:
        """Task identifiers accepted by :meth:`reset`."""

    @abc.abstractmethod
    def num_init_states(self, task: str) -> int:
        """Number of registered initial states for ``task``."""

    @abc.abstractmethod
    def reset(self, task: str, init_state: int, seed: int = 0) -> PublicObservation:
        """Reset to registered initial state ``init_state`` of ``task``."""

    @abc.abstractmethod
    def public_observation(self) -> PublicObservation:
        """Current zero-privilege observation."""

    @abc.abstractmethod
    def step_action_chunk(self, chunk: np.ndarray) -> PublicObservation:
        """Execute one ACT action chunk (already un-normalised) and return the new observation."""

    @abc.abstractmethod
    def success(self) -> bool:
        """Scoring only. Never feed this into a policy, monitor or router."""

    @abc.abstractmethod
    def max_steps(self, task: str) -> int:
        """Episode horizon in control steps."""

    # ---------------- state forking ----------------
    @abc.abstractmethod
    def snapshot(self) -> Any:
        """Return an opaque, restorable copy of the full simulator state."""

    @abc.abstractmethod
    def restore(self, state: Any) -> PublicObservation:
        """Restore a state produced by :meth:`snapshot` (bit-exact where the simulator allows)."""

    # ---------------- agent mode (harness) ----------------
    @abc.abstractmethod
    def execute_agent_decision(self, decision: dict[str, Any], budget_steps: int) -> dict[str, Any]:
        """Execute one validated Agent-mode decision (harness tool calls) and return receipts.

        Returned dict must contain ``controls`` (int, control steps consumed) and
        ``return_act`` (bool, whether the Agent handed control back to ACT).
        """

    @abc.abstractmethod
    def canonical_reset(self, mode: str = "table_repaired") -> dict[str, Any]:
        """Return the arm(s) to the canonical visual manifold before resuming ACT."""

    def fixed_program(self, task: str) -> dict[str, Any] | None:
        """Optional scripted recovery used by the ``fixed_program`` branch."""
        return None

    def close(self) -> None:  # pragma: no cover - optional
        pass
