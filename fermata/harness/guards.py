"""Loop & action-budget guards for core harness (perception calls do not consume physical budget)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

MIN_MOVE_MM = 3.0
MIN_ROT_DEG = 2.0
PROGRESS_EE_MM = 5.0
PROGRESS_APERTURE = 0.10
PERCEPTION_ONLY_TOOLS = frozenset({"observe", "ground", "locate", "verify"})
PHYSICAL_ACTION_TOOLS = frozenset({"move", "move_to", "gripper", "grasp_3d", "nudge_3d"})


@dataclass
class LoopGuardStateCore:
    """Separates physical action budget (e.g., 8 in short_handoff) from total rounds (e.g., 14)."""

    max_decisions: int = 14
    max_physical_actions: int = 8
    max_no_progress_rounds: int = 8
    rounds_used: int = 0
    physical_actions_used: int = 0
    perception_only_rounds: int = 0
    no_progress_rounds: int = 0
    last_signature: str | None = None
    last_had_progress: bool = True
    parse_errors: int = 0
    duplicate_blocks: int = 0
    zero_motion_blocks: int = 0
    redundant_gripper_blocks: int = 0
    recent_controls: list[np.ndarray] = field(default_factory=list)

    def signature(self, calls: list[dict[str, Any]]) -> str:
        return json.dumps(calls, sort_keys=True, separators=(",", ":"))

    def check_duplicate_no_progress(self, calls: list[dict[str, Any]]) -> str | None:
        sig = self.signature(calls)
        if sig == self.last_signature and not self.last_had_progress:
            self.duplicate_blocks += 1
            return "Exact duplicate call sequence repeated after a no-progress round; change approach or target."
        return None

    def check_move_non_trivial(self, delta_mm: list[float], rot_deg: list[float]) -> str | None:
        d_norm = float(np.linalg.norm(delta_mm))
        r_norm = float(np.linalg.norm(rot_deg))
        if d_norm < MIN_MOVE_MM and r_norm < MIN_ROT_DEG:
            self.zero_motion_blocks += 1
            return (
                f"Rejected trivial/zero move (|delta_mm|={d_norm:.2f} < {MIN_MOVE_MM}, "
                f"|rot_deg|={r_norm:.2f} < {MIN_ROT_DEG}); 0 native controls spent."
            )
        return None

    def check_move_to_non_trivial(
        self, target_xyz_mm: list[float], current_xyz_mm: list[float], rpy_deg: list[float] | None
    ) -> str | None:
        d_norm = float(np.linalg.norm(np.asarray(target_xyz_mm) - np.asarray(current_xyz_mm)))
        if d_norm < MIN_MOVE_MM and rpy_deg is None:
            self.zero_motion_blocks += 1
            return f"Rejected trivial move_to (distance {d_norm:.2f} mm < {MIN_MOVE_MM} mm); 0 native controls spent."
        return None

    def check_redundant_gripper(self, arm: str, state: str, robot_state: dict[str, Any]) -> str | None:
        ap = float(robot_state[f"{arm}_gripper_aperture"])
        cmd = float(robot_state[f"{arm}_gripper_commanded"])
        if state == "open" and cmd >= 0.8 and ap >= 0.8:
            self.redundant_gripper_blocks += 1
            return f"Redundant gripper open rejected: {arm} gripper is already open (aperture={ap:.3f})."
        if state == "close" and cmd < 0.2:
            joint_idx = 6 if arm == "left" else 13
            tail = self.recent_controls[-4:]
            sustained = len(tail) == 4 and all(float(a[joint_idx]) < 0.2 for a in tail)
            if ap < 0.08 or sustained:
                self.redundant_gripper_blocks += 1
                return (
                    f"Redundant gripper close rejected: {arm} gripper is already commanded closed "
                    f"(aperture={ap:.3f}). Move/re-align instead of closing again."
                )
        return None

    def record_round_outcome(
        self,
        calls: list[dict[str, Any]] | None,
        *,
        max_ee_disp_mm: float,
        max_aperture_delta: float,
        executed_physical_actions: int = 0,
    ) -> bool:
        """Update counters; perception-only rounds do NOT consume physical action budget."""
        self.rounds_used += 1
        self.physical_actions_used += int(executed_physical_actions)
        is_perception_only = (
            calls is not None
            and len(calls) > 0
            and all(c.get("tool") in PERCEPTION_ONLY_TOOLS for c in calls)
            and executed_physical_actions == 0
        )
        if is_perception_only:
            self.perception_only_rounds += 1

        progressed = (max_ee_disp_mm > PROGRESS_EE_MM) or (max_aperture_delta > PROGRESS_APERTURE)
        if progressed:
            self.no_progress_rounds = 0
        else:
            self.no_progress_rounds += 1
        self.last_had_progress = progressed
        if calls is not None:
            self.last_signature = self.signature(calls)
        return progressed

    def remaining_physical_actions(self) -> int:
        return max(0, self.max_physical_actions - self.physical_actions_used)

    def remaining_decisions(self) -> int:
        return max(0, self.max_decisions - self.rounds_used)

    def budget_exhausted_reason(self) -> str | None:
        if self.physical_actions_used >= self.max_physical_actions:
            return "physical_action_budget_exhausted"
        if self.rounds_used >= self.max_decisions:
            return "decision_budget_exhausted"
        if self.no_progress_rounds >= self.max_no_progress_rounds:
            return "no_progress_window_exhausted"
        return None
