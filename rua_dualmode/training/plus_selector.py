"""Offline selector supervision and extension interfaces. ACT and AGENT are frozen."""

from __future__ import annotations
from rua_dualmode.paths import RUN_DIR

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import CFG, MATRIX, ROOT, fingerprint, policy_identity, require_permit
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import native_chunk
from rua_dualmode.router.common_suffix import option_return
from rua_dualmode.libero.state_forking.libero_plus import protocol, split_for
from rua_dualmode.router.selector import advantage, regress

FEATURES = 284


class FrozenPolicy(Protocol):
    def act(self, observation, history): ...
    def agent(self, observation, history, tool_feedback): ...


class OnlineRL(Protocol):
    def update_selector(
        self, policy: FrozenPolicy, sampled_options, returns, evaluation_callback: Callable
    ): ...


def selector_sft_loss(logits, targets):
    """Binary cross-entropy for AGENT-vs-ACT logits, evaluated on synthetic arrays in code-only mode."""
    return np.mean(np.logaddexp(0.0, logits) - targets * logits)


def policy_gradient_loss(log_prob, returns, baseline):
    """Scalar REINFORCE objective; caller owns selector gradients and a matching option protocol."""
    return -(log_prob * (returns - baseline)).mean()


def _validate_proposal_accounting(pair):
    shared = pair["shared_proposal"]
    cost, request = shared["wall_s"], shared["request"]
    chunk = native_chunk(shared["actions"])
    if (
        shared["state_hash"] != pair["state_hash"]
        or not request["id"]
        or not math.isfinite(cost)
        or not 0 <= request["rpc_s"] <= cost
        or not request["ok"]
        or request["mode"] != "ACT"
        or not np.array_equal(pair["features"][: chunk.size], chunk.ravel())
    ):
        raise ValueError("Invalid shared fork proposal")
    budget = max(0.0, pair["remaining_wall_s"] - cost)
    for arm in pair["arms"].values():
        execution = arm["execution_wall_s"]
        if (
            arm["shared_proposal_id"] != request["id"]
            or arm["shared_proposal_wall_s"] != cost
            or arm["execution_budget_s"] != budget
            or not math.isfinite(execution)
            or execution < 0
            or not math.isclose(arm["wall_s"], cost + execution, rel_tol=0, abs_tol=1e-9)
            or arm["elapsed_s"] != arm["wall_s"]
            or any(call["id"] == request["id"] for call in arm["policy_calls"])
            or (budget == 0 and (arm["ticks"] or arm["policy_calls"] or arm["reason"] != "wall_budget"))
        ):
            raise ValueError("Inconsistent shared proposal debit or branch time")


@dataclass(frozen=True)
class PairedReturnDataset:
    rows: tuple
    design: dict
    success_deltas: dict

    @classmethod
    def load(cls, pairs, identity):
        design = protocol(identity)
        seen, rows, deltas = set(), [], {}
        for pair in pairs:
            h = pair["state_hash"]
            if h in seen or pair["protocol"] != design:
                raise ValueError("Duplicate state or incompatible paired protocol")
            seen.add(h)
            spec = pair["task_spec"]
            if (
                fingerprint(spec) != pair["identity"]
                or spec["suite"] != pair["suite"]
                or spec["original_task"] != pair["original"]
                or spec["revision"] != design["benchmark_revision"]
                or pair["instance"] != f"{spec['suite']}/{spec['instance_id']}"
            ):
                raise ValueError("Original-task group differs from frozen instance")
            split = split_for(pair["suite"], pair["original"])
            if split != pair["split"]:
                raise ValueError("Base-task split leakage")
            if set(pair["arms"]) != {"ACT", "AGENT"}:
                raise ValueError("Both arms are required")
            remaining = design["horizons"][pair["suite"]] - pair["tick"]
            wall = pair["remaining_wall_s"]
            if not 0 < wall <= design["wall_s"] or remaining <= 0:
                raise ValueError("Invalid remaining fork budget")
            _validate_proposal_accounting(pair)
            for mode, r in pair["arms"].items():
                if (
                    r["start"] != h
                    or r["policy"] != identity
                    or r["suffix"] != "B0"
                    or r["wall_budget_s"] != wall
                    or r["tick_budget"] != remaining
                    or r["identity"] != pair["identity"]
                    or r["purpose"] != "state_fork"
                    or r["forced_mode"] != mode
                    or r["start_tick"] != pair["tick"]
                    or not 0 <= r["ticks"] <= remaining
                    or r["reason"] in {"policy_error", "infrastructure_error"}
                    or r["agent_requests"] > (design["agent_requests"] if mode == "AGENT" else 0)
                ):
                    raise ValueError("Incompatible fork boundaries, budget or continuation")
                expected = option_return(
                    r["success"], r["elapsed_s"], design["wall_s"], design["time_weight"]
                )
                if not np.isclose(expected, pair["returns"][mode], rtol=0, atol=1e-10):
                    raise ValueError("Invalid recorded return")
            target = pair["returns"]["AGENT"] - pair["returns"]["ACT"]
            x = np.asarray(pair["features"], dtype=float)
            if (
                x.shape != (FEATURES,)
                or not np.isfinite(x).all()
                or not np.isclose(pair["advantage"], target)
            ):
                raise ValueError("Invalid advantage target or public feature vector")
            deltas[h] = int(pair["arms"]["AGENT"]["success"]) - int(pair["arms"]["ACT"]["success"])
            rows.append((split, (pair["suite"], pair["original"]), x, target, pair["tick"], h))
        return cls(tuple(rows), design, deltas)

    def supervision(self, split):
        """Selector SFT labels and continuous regression targets from same-state returns."""
        return [
            {"features": x, "mode": "AGENT" if y > 0 else "ACT", "advantage": y, "tick": tick}
            for group, _, x, y, tick, _ in self.rows
            if group == split
        ]


def diagnostics(head, examples):
    x = np.stack([r["features"] for r in examples])
    y = np.asarray([r["advantage"] for r in examples])
    pred = advantage(head["regression"], x)
    probability = np.mean(pred[:, None] - head["dev_overprediction"] > head["threshold"], axis=1)
    choice = (
        head["enabled"]
        & (pred > head["threshold"])
        & (probability >= MATRIX["min_confidence"])
        & np.array([r.get("tick", 8) > 0 for r in examples])
    )
    gain = np.where(choice, y, 0.0)
    return {
        "n": len(x),
        "mean_gain_over_act": float(gain.mean()),
        "regret": float(np.mean(np.maximum(y, 0.0) - gain)),
        "brier_positive_net_gain": float(np.mean((probability - (y > head["threshold"])) ** 2)),
        "advantage_mae": float(np.mean(np.abs(pred - y))),
        "agent_choices": int(choice.sum()),
        "false_takeovers": int(np.sum(choice & (y <= 0))),
        "false_takeover_rate": float(np.mean(y[choice] <= 0)) if choice.any() else None,
    }


def fit_selector(data, callback=None):
    """Ridge on train groups only. Select the conservative entry threshold on dev midpoints."""
    from collections import Counter

    train = [r for r in data.rows if r[0] == "train"]
    dev = [r for r in data.rows if r[0] == "dev" and r[4] > 0]
    if len(train) < 2 or len(dev) < 2:
        raise ValueError("Need independent train and development pairs, including mid-episode dev states")
    counts = Counter(r[1] for r in train)
    model = regress(
        np.stack([r[2] for r in train]),
        np.asarray([r[3] for r in train]),
        np.asarray([1 / counts[r[1]] for r in train]),
        1.0,
    )
    pred = advantage(model, np.stack([r[2] for r in dev]))
    y = np.asarray([r[3] for r in dev])
    residual = (pred - y).tolist()
    success_delta = np.asarray([data.success_deltas[r[5]] for r in dev])
    best, threshold = 0.0, None
    for t in sorted({0.0, *(max(0.0, float(p)) for p in pred)}, reverse=True):
        mask = (pred > t) & (np.mean(pred[:, None] - residual > t, axis=1) >= MATRIX["min_confidence"])
        gain = float(np.mean(np.where(mask, y, 0.0)))
        if gain > best and success_delta[mask].sum() >= 0:
            best, threshold = gain, t
    head = {
        "version": "plus-temporal-advantage-v1",
        "regression": model,
        "dev_overprediction": residual,
        "enabled": threshold is not None,
        "threshold": threshold or 0.0,
        "protocol": data.design,
        "setting": "adapted",
        "features": FEATURES,
        "fit_states": [r[5] for r in train],
        "calibration_states": [r[5] for r in dev],
    }
    if callback:
        callback("dev", diagnostics(head, [{"features": r[2], "advantage": r[3], "tick": r[4]} for r in dev]))
    return head


def legacy_head(adapter):
    from rua_dualmode.libero.evaluation.weights import file_sha256

    frozen = json.loads((RUN_DIR / "dual_policy.json").read_text())
    file = ROOT / frozen["selector"]
    if file_sha256(file) != frozen["selector_sha256"]:
        raise ValueError("Legacy selector digest mismatch")
    head = json.loads(file.read_text())
    if (
        head["adapter_sha256"] != policy_identity(adapter)["adapter_sha256"]
        or head["feature_version"] != 1
        or len(head["w"]) != 244
    ):
        raise ValueError("Legacy selector requires its frozen normal adapter")
    return head


def read_head(file, adapter):
    head = json.loads(file.read_text())
    if (
        head["version"] != "plus-temporal-advantage-v1"
        or head["protocol"] != protocol(policy_identity(adapter))
        or head["setting"] != "adapted"
        or head["features"] != FEATURES
        or type(head["enabled"]) is not bool
        or not np.isfinite(head["threshold"])
        or head["threshold"] < 0
        or not head["dev_overprediction"]
        or not np.isfinite(head["dev_overprediction"]).all()
    ):
        raise ValueError("Selector does not match the frozen protocol")
    reg = head["regression"]
    for key in ("w", "mean", "scale"):
        if np.shape(reg[key]) != (FEATURES,) or not np.isfinite(reg[key]).all():
            raise ValueError("Invalid regression head")
    if not np.isfinite(reg["bias"]) or np.min(reg["scale"]) <= 0:
        raise ValueError("Invalid regression scaling")
    return head


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", type=Path, nargs="+")
    p.add_argument("--out", type=Path)
    p.add_argument("--adapter", choices=CFG["adapters"], default="normal")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--permit", type=Path)
    args = p.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"features": FEATURES, "protocol": protocol(policy_identity(args.adapter))}))
        return
    require_permit(args.permit, "fit")
    if not args.pairs or not args.out:
        p.error("--pairs and a fresh --out file required")
    data = PairedReturnDataset.load(
        (json.loads(f.read_text()) for f in args.pairs), policy_identity(args.adapter)
    )
    if any(r[0] == "test" for r in data.rows):
        raise ValueError("Test pairs cannot enter training or calibration")
    head = fit_selector(data)
    with args.out.open("x") as f:
        json.dump(head, f, allow_nan=False, indent=2)
    print(fingerprint(head))


if __name__ == "__main__":
    main()
