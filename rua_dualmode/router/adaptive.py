"""Causal Plus progress features and the one-takeover policy state machine."""

from dataclasses import dataclass
import math

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, MATRIX
from rua_dualmode.router.selector import advantage, features


@dataclass(frozen=True)
class ModeDecision:
    mode: str
    predicted_advantage: float | None
    confidence: float | None
    reason_code: str


def progress(prior, actions):
    state = np.asarray(prior["proprio"])[-4:]
    commands = np.asarray(actions, dtype=float).reshape(-1, 7)[-24:]
    if not len(commands):
        return 0.0, 0.0, False
    displacement = float(np.linalg.norm(state[-1, :3] - state[0, :3]))
    effort = float(np.linalg.norm(commands[:, :3], axis=1).mean())
    stall = (
        len(commands) >= MATRIX["stall_window_chunks"] * 8
        and displacement < MATRIX["stall_translation_m"]
        and effort >= MATRIX["stall_command_norm"]
    )
    return displacement, effort, stall


def temporal_features(goal, prior, proposal, actions, step):
    if len(actions) != step or step < 0 or step % 8:
        raise ValueError("Expected executed actions up to a native decision boundary")
    if len(prior["proprio"]) != min(9, step // 8 + 1):
        raise ValueError("Causal proprio history does not match fork tick")
    base = features(goal, prior, proposal, step)  # frozen 244D public baseline
    recent = np.asarray(actions[-24:], dtype=float).reshape(-1, 7)
    last = recent[-1] if len(recent) else np.zeros(7)
    means = [chunk.mean(0) for chunk in recent.reshape(-1, 8, 7)[::-1]]
    means.extend(np.zeros(7) for _ in range(3 - len(means)))
    delta = np.diff(np.asarray(prior["proprio"])[-2:], axis=0)
    measured = delta[-1] if len(delta) else np.zeros(8)
    distance, effort, stall = progress(prior, actions)
    # Unitless directional discrepancy; do not subtract OSC commands from metres.
    u, v = means[0][:3], measured[:3]
    alignment = float(u @ v / max(1e-9, np.linalg.norm(u) * np.linalg.norm(v)))
    result = np.concatenate([base, last, *means, measured, [distance, effort, alignment, float(stall)]])
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite public features")
    return result


class AdaptiveSelector:
    def __init__(self, baseline, head=None):
        if baseline not in {**MATRIX["baselines"], **MATRIX["diagnostics"], "T284":"temporal_raw_advantage"}:
            raise ValueError("Unknown Plus baseline")
        self.baseline, self.head = baseline, head
        self.used = False
        self.active = False
        self.requests = 0
        self.finished = False

    def decide(self, prior, actions, x=None):
        def choose(mode, reason, value=None, confidence=None):
            if mode == "AGENT":
                self.active = self.used = True
            return ModeDecision(mode, value, confidence, reason)

        if self.active:
            return choose("AGENT", "option_in_progress")
        if self.used:
            return choose("ACT", "native_continuation")
        if self.baseline == "B1" or self.baseline == "B2":
            return choose("AGENT", "forced_option")
        if self.baseline == "R244":
            value = float(advantage(self.head, x[:244]))
            return choose("AGENT" if value > 0 else "ACT", "legacy_ridge", value)
        if self.baseline == "B0" or len(actions) == 0:
            return choose("ACT", "native_default")
        if self.baseline == "B3" and progress(prior, actions)[2]:
            return choose("AGENT", "public_stall")
        if self.baseline not in {"B4","T284"} or self.head is None:
            return choose("ACT", "native_default")
        estimate = float(advantage(self.head["regression"], x))
        if self.baseline == "T284":
            return choose("AGENT" if estimate > 0 else "ACT", "uncalibrated_temporal_sign", estimate)
        # One-sided dev residual quantile. Confidence is the empirical fraction
        # of dev residuals for which the estimated net gain clears the threshold.
        threshold = self.head["threshold"]
        residual = np.asarray(self.head["dev_overprediction"])
        confidence = float(np.mean(estimate - residual > threshold))
        if (
            self.head["enabled"]
            and math.isfinite(estimate)
            and estimate > threshold
            and confidence >= MATRIX["min_confidence"]
        ):
            return choose("AGENT", "validated_positive_advantage", estimate, confidence)
        return choose("ACT", "insufficient_advantage", estimate, confidence)

    def after_program(self, completed, *, physical_limit=False):
        if not self.active:
            raise RuntimeError("No active agent option")
        self.requests += 1
        cap = CFG["always_agent_requests"] if self.baseline == "B1" else CFG["max_option_requests"]
        if completed or physical_limit or self.requests >= cap:
            self.active = False
            self.finished = self.baseline == "B1"
            if physical_limit and not completed:
                return "option_tick_budget"
            return "program_completed" if completed else "program_budget"
        return "feedback"
