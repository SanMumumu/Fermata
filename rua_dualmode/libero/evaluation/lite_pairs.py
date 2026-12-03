"""Audit physical traces and per-state counterfactual outcomes without mixing repetitions or policies."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import native_chunk
from rua_dualmode.router.array_digest import digest
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import ARMS, DESIGN, base_contract, start_digest, write_json


def _jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def audit_arm(file):
    branch = file.parent
    row = json.loads(file.read_text())
    design = json.loads((branch / "design.json").read_text())
    proof = json.loads((branch / "restore-proof.json").read_text())
    meta = json.loads((Path(row["fork"]) / "fork.json").read_text())
    start = start_digest(meta)
    arm, n, opt = row["arm"], row["ticks"], row["option_ticks"]
    spec = meta["context"]["spec"]
    if (
        row["purpose"] != "state_fork" or arm not in ARMS or design["version"] != DESIGN
        or fingerprint(meta) != design["fork_manifest_sha256"]
        or (Path(row["fork"]) / "fork.sha256").read_text() != fingerprint(meta)
        or start != row["state_hash"] or start != design["start_hash"]
        or design["base"] != base_contract(row["policy"]) or base_contract(meta["context"]["source_policy"]) != design["base"]
        or fingerprint(design) != row["design_sha256"] or row["tick"] != meta["step"]
        or row["suite"] != spec["suite"] or row["original_task"] != spec["original_task"]
        or row["instance"] != f"{spec['suite']}/{spec['instance_id']}"
        or row["split"] != split_for(spec["suite"], spec["original_task"])
        or row["state_hash"] != design["start_hash"] or row["tick_budget"] != design["tick_budget"]
        or row["wall_budget_s"] != design["wall_budget_s"]
        or row["tick_budget"] != spec["max_ticks"] - meta["step"]
        or not proof["all_fields_and_histories_exact_after_restore"]
        or any(d["max_lsb"] > 1 for d in proof["renderer_differences"])
    ):
        raise ValueError(f"Fork, policy, split or restoration evidence mismatch in {file}")
    if (row["reason"] not in {"success", "tick_budget", "wall_budget"}
            or row["success"] != row["official_final_success"] or row["success"] != (row["reason"] == "success")
            or row["reason"] == "tick_budget" and n != row["tick_budget"]
            or not math.isfinite(row["wall_s"]) or not 0 <= row["wall_s"] <= row["end_to_end_s"]
            or n > row["tick_budget"] or not 0 <= opt <= min(design["option_steps"], row["tick_budget"]-design["suffix_steps"])
            or opt + row["suffix_ticks"] != n or row["handoff"]["tick"] != row["tick"] + opt):
        raise ValueError(f"Unsupported outcome or budget in {file}")
    actions = np.load(branch / "executed_actions.npy", allow_pickle=False)
    start_chunk = native_chunk(np.load(branch / "native_start.npy", allow_pickle=False))
    ticks = _jsonl(branch / "ticks.jsonl")
    if (len(ticks) != n or actions.shape != (n, 7) or not np.isfinite(actions).all()
            or [x["tick"] for x in ticks] != list(range(row["tick"] + 1, row["tick"] + n + 1))
            or not np.array_equal(np.array([x["action"] for x in ticks]).reshape(-1, 7), actions)
            or digest(start_chunk) != row["first_proposal_sha256"] or not (branch / "episode.mp4").stat().st_size):
        raise ValueError(f"Missing or changed recorded trajectory in {file}")
    cursor = opt
    for event in _jsonl(branch / "suffix_events.jsonl"):
        if "native_proposal" in event:
            chunk = native_chunk(event["native_proposal"])
            last = min(cursor + len(chunk), n)
            if event["tick"] != row["tick"] + cursor or not np.array_equal(chunk[:last-cursor], actions[cursor:last]):
                raise ValueError(f"Suffix differs from genuine native chunks in {file}")
            cursor = last
    if cursor != n:
        raise ValueError(f"Unaccounted native ticks in {file}")
    events = _jsonl(branch / "option_events.jsonl")
    if arm == "A0" and (opt or not np.array_equal(actions[:8], start_chunk[:min(8, n)])):
        raise ValueError("Native branch did not consume its actual proposal")
    if arm == "A1":
        prior = np.load(Path(row["fork"]) / "actions_before_boundary.npy", allow_pickle=False, mmap_mode="r")
        cmd = [0.] * 6 + [prior[-1, -1] if len(prior) else -1.]
        if not np.equal(actions[:opt], cmd).all():
            raise ValueError("Hold changed the original six-axis or gripper command")
    if arm == "A2":
        desired=row.get("requested_replan_steps")
        if desired is not None and (type(desired) is not int or not 0 <= desired <= design["option_steps"]
                or opt > desired or (row["suffix_ticks"] and opt != min(desired, row["tick_budget"]-design["suffix_steps"]))):
            raise ValueError("Replan duration differs from its actual control receipt")
        cursor = 0
        for e in events:
            last = min(opt, cursor + e["prefix_length"])
            plan = native_chunk(e["native_proposal"])
            if (e["tick"] != row["tick"] + cursor or e["prefix_length"] > design["replan_steps"]
                    or not np.array_equal(plan[:last-cursor], actions[cursor:last])):
                raise ValueError("Replanning crossed its execution horizon")
            cursor = last
        if cursor != opt:
            raise ValueError("Missing replan event")
    if arm in {"A3", "A4", "A5", "TA"}:
        cursor = row["tick"]
        for i, e in enumerate(events):
            if e["turn"] != i or e["tick"] != cursor or e["after_tick"] < cursor:
                raise ValueError("Non-causal tool event order")
            if arm in {"A3", "A4", "TA"} and (e["receipt"]["steps"] != e["after_tick"]-cursor
                    or e["receipt"]["executed"] != (e["after_tick"] > cursor)):
                raise ValueError("Tool receipt differs from the executed movement")
            cursor = e["after_tick"]
        if cursor != row["tick"] + opt or len(events) != row["option_calls"]:
            raise ValueError("Incomplete option events")
    from rua_dualmode.libero.agent_harness.physical_pixel_wire import MM_VARIANTS, contract_digest, decode_for
    variant=row["policy"].get("adapter_variant")
    if arm=="A4" and variant in MM_VARIANTS:
        from rua_dualmode.libero.agent_harness.lite_units import decode_program
        if row["policy"]["adapter_contract_sha256"]!=contract_digest(variant):
            raise ValueError("Different frozen millimeter output codec")
        calls=[c for c in row["policy_calls"] if c["mode"]=="LITE" and c["ok"]]
        if len(calls)<len(events) or (row["reason"]!="wall_budget" and len(calls)!=len(events)):
            raise ValueError("Missing raw millimeter model decision")
        for call, event in zip(calls,events):
            try:
                canonical=decode_for(variant,call["raw_program"])
            except ValueError as exc:
                receipt=event["receipt"]
                if (event["program"]!=call["raw_program"] or call["canonical_program"] is not None
                        or call["representation_error"]!=str(exc) or receipt["executed"] or receipt["ok"]
                        or receipt["error"]!=str(exc)):
                    raise ValueError("Invalid millimeter decision was changed or executed") from exc
            else:
                if (event["program"]!=canonical or call["canonical_program"]!=canonical
                        or call["representation_error"] is not None):
                    raise ValueError("Executed call differs from raw millimeter model output")
    if arm in {"A3", "A4", "TA"}:
        decisions = _jsonl(branch / "lite_decisions.jsonl") if events else []
        past = []
        if len(events) != len(decisions):
            raise ValueError("Incomplete student decision history")
        prefix = np.load(Path(row["fork"]) / "actions_before_boundary.npy", allow_pickle=False)
        all_actions = np.concatenate((prefix, actions))
        with np.load(Path(row["fork"]) / "public.npz", allow_pickle=False) as initial:
            start_proprio = initial["proprio"]
            start_views = [initial[k] for k in ("agentview", "wrist")]
            for k, v in zip(("proprio", "agentview", "wrist"), (start_proprio, *start_views)):
                if digest(v) != meta["public_signatures"][k]:
                    raise ValueError("Damaged public input archive")
        proprio_at = {r["tick"]: r["proprio"] for r in ticks}
        proprio_at[row["tick"]] = start_proprio
        for r, e in zip(decisions, events):
            allowed = {"turn", "instruction", "images", "proprio", "executed_actions", "turns", "program"}
            before = e["tick"]
            recorded_actions = np.asarray(r["executed_actions"]).reshape(-1, 7)
            if (set(r) != allowed or r["turn"] != e["turn"] or r["program"] != e["program"]
                    or r["instruction"] != spec["registry_instruction"] or r["turns"] != past[-16:]
                    or not np.array_equal(all_actions[max(0, before - 24):before], recorded_actions)
                    or not np.array_equal(r["proprio"], proprio_at[before])
                    or len(r["images"]) != 2 or not all((branch / img).is_file() for img in r["images"])):
                raise ValueError(f"Non-causal Lite training row in {file}")
            if before == row["tick"]:
                from PIL import Image
                for img, initial_view in zip(r["images"], start_views):
                    with Image.open(branch / img) as view:
                        if not np.array_equal(np.asarray(view.convert("RGB")), initial_view[:, ::-1]):
                            raise ValueError("Lite decision image differs from the verified current public frame")
            past.append({"program": e["program"], "receipt": e["receipt"]})
    return row


def compare(paths, candidate):
    """One independently recorded instance of each arm forms a pair; no averaging retries."""
    rows = [audit_arm(p) for p in paths]
    by_arm = {r["arm"]: r for r in rows}
    need = {"A0", "A1", "A2", candidate}
    if candidate == "A4":
        need.add("A3")
    if len(rows) != len(by_arm) or not need <= by_arm.keys():
        raise ValueError(f"Need one run of each required arm {sorted(need)}, optional A5")
    for key in ("design_sha256", "state_hash", "first_proposal_sha256", "tick_budget", "wall_budget_s"):
        if len({r[key] for r in rows}) != 1:
            raise ValueError(f"Unmatched {key}; no paired label")
    ref, run = by_arm["A0"], by_arm[candidate]
    cheap = sorted(need - {candidate})
    strongest = [a for a in cheap if by_arm[a]["success"]]
    n = run["option_ticks"]
    if ref["success"] and not run["success"]:
        verdict = "broke_native_success"
    elif not (run["success"] and not ref["success"]):
        verdict = "no_rescue"
    elif not n:
        verdict = "zero_tick_outcome_change"
    elif strongest:
        verdict = "also_rescued_by_" + "_".join(strongest)
    elif by_arm["A1"]["option_ticks"] != n:
        verdict = "exclusive_outcome_needs_duration_matched_hold_and_physical_review"
    else:
        verdict = "exclusive_outcome_needs_physical_review_and_independent_repeat"
    return {
        "state_hash": ref["state_hash"], "instance": ref["instance"], "tick": ref["tick"],
        "original": f"{ref['suite']}/{ref['original_task']}", "split": ref["split"],
        "design_sha256": ref["design_sha256"], "first_proposal_sha256": ref["first_proposal_sha256"],
        "candidate": candidate, "verdict": verdict,
        "cheap_success": strongest, "candidate_success": run["success"],
        "delta_vs_native": int(run["success"]) - int(ref["success"]),
        "delta_vs_best_cheap_at_state": int(run["success"]) - int(bool(strongest)),
        "arms": {r["arm"]: {k: r[k] for k in ("success", "option_ticks", "suffix_ticks", "wall_s",
                                               "end_to_end_s", "policy", "teacher")} for r in rows},
        "files": [str(p.resolve()) for p in paths],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", choices=("A3", "A4"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("results", nargs="+", type=Path, help="result.json from each arm of one fork")
    args = p.parse_args()
    write_json(args.out, compare(args.results, args.candidate))


if __name__ == "__main__":
    main()
