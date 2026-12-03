"""Paired effects on a frozen panel of LIBERO-Plus landmarks. Read-only CPU analysis."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import re
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import beta, norm

from rua_dualmode.libero.benchmark.libero_plus.config import CFG
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import write_json

MATCH = ("state_hash", "design_sha256", "first_proposal_sha256", "tick_budget", "wall_budget_s")
BOOTSTRAP_SEED = 20261120


def read(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(row) for row in stream]


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag(args, key, default=None):
    return args[args.index(key) + 1] if key in args else default


def video_check(path, frames):
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,width,height",
            "-of",
            "json",
            str(path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=20,
        check=True,
    )
    (stream,) = json.loads(probe.stdout)["streams"]
    if int(stream["nb_frames"]) != frames or (stream["width"], stream["height"]) != (512, 256):
        raise ValueError("Video dimensions or frame count differ from the recorded steps")


def enrolled(panel, *, reset=False):
    result = {}
    for source in panel["cases"]:
        case = dict(source)
        if reset:
            case.update(
                registered_landmark_tick=source["boundary"]["tick"],
                boundary={"tick": 0},
                fork_path=source.get("reset_fork_path"),
                prefix_wall_s=None,
            )
        key = (case["instance"], case["boundary"]["tick"])
        if key in result:
            raise ValueError(f"Duplicate pre-enrolled state {key}")
        if key[1] is None and case.get("fork_path") is None:
            result[key] = case
            continue
        if type(key[1]) is not int or key[1] < 0 or key[1] % 8:
            raise ValueError("Invalid native boundary in panel")
        result[key] = case
    if not result:
        raise ValueError("Empty population")
    return result


def attempt_paths(panel, queue_dir, branch_dir):
    by_name = {inst.replace("/", "-") + "-" + str(tick): (inst, tick) for inst, tick in panel}
    for queue in sorted(queue_dir.glob("*.json"), key=lambda p: (p.stat().st_mtime_ns, p.name)):
        for item in read(queue):
            # Exclude out-of-panel instances before reading any arm outcomes.
            if item["name"] not in by_name:
                continue
            key = by_name[item["name"]]
            registered_fork = panel[key].get("fork_path")
            if registered_fork and Path(registered_fork).resolve() != Path(item["fork"]).resolve():
                continue
            folder = branch_dir / queue.stem / item["name"]
            params = item["args"]
            arms = params[params.index("--arms") + 1 :]
            for arm in arms:
                if arm.startswith("--"):
                    break
                yield key, arm, Path(item["fork"]), folder / arm, params, queue


def _recipe(r, inv):
    teacher = r["teacher"]
    recipe = teacher.get("variant", "geometry")
    sha = teacher["sha256"]
    base = teacher.get("base_teacher_sha256", sha)
    sensor = inv.get("perception_mode", "primary")
    return recipe, sha, base, sensor


def policy_label(arm, params, checkpoint, candidate_arm, geometries, perception_mode="primary"):
    if arm in {"A3", "A4"} and flag(params, "--perception-mode", "primary") != perception_mode:
        return None
    if arm == "A4":
        used = flag(params, "--lite-checkpoint")
        return "candidate" if candidate_arm == "A4" and used and Path(used).resolve() == checkpoint else None
    if arm == "A0" and "--act-checkpoint" in params:
        used = Path(flag(params, "--act-checkpoint")).resolve()
        return "candidate" if candidate_arm == "A0" and used == checkpoint else None
    if arm == "A1" and "--hold-steps" in params:
        return "matched_hold"
    if arm == "A3":
        kind = flag(params, "--teacher", "geometry")
        return "A3:" + kind if kind in geometries else None
    if arm == "A5":
        return "A5:" + flag(params, "--full-adapter", "recovery")
    return arm if arm in {"A0", "A1", "A2", "TA"} else None


def arm_summary(path, row):
    events = lines(path / "option_events.jsonl")
    calls = row["policy_calls"]
    if not calls or calls[0]["id"] != row["first_proposal_request"]["id"]:
        raise ValueError("Missing common-state native request")
    ids = [c["id"] for c in calls]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate RPC id in an arm")
    t = np.asarray(row["handoff"]["eef_delta_m"])
    out = {
        k: row[k]
        for k in (
            *MATCH,
            "success",
            "option_ticks",
            "suffix_ticks",
            "option_wall_s",
            "wall_s",
            "end_to_end_s",
            "option_calls",
        )
    }
    prefix = np.load(Path(row["fork"]) / "actions_before_boundary.npy", allow_pickle=False, mmap_mode="r")
    option = np.load(path / "executed_actions.npy", allow_pickle=False, mmap_mode="r")[: row["option_ticks"]]
    hold = np.array([0.0] * 6 + [prefix[-1, -1] if len(prefix) else -1.0])
    nonhold = int((np.abs(option - hold).max(axis=1) > 1e-6).sum()) if len(option) else 0
    receipts = [e["receipt"] for e in events if "receipt" in e]
    verified_delta = False
    for receipt in receipts:
        value = receipt.get("value") or {}
        if (
            receipt["call"] == "verify"
            and value.get("correspondence") == "supported"
            and value.get("target_delta_m") is not None
            and value.get("object_motion_resolution_m") is not None
            and np.linalg.norm(value["target_delta_m"]) > value["object_motion_resolution_m"]
        ):
            verified_delta = True
    tools = lines(path / "tool_calls.jsonl") if (path / "tool_calls.jsonl").is_file() else []
    design = read(path / "design.json")
    hold_dose = row.get("requested_hold_steps")
    if row["arm"] == "A1" and hold_dose is None:
        hold_dose = min(design["option_steps"], design["tick_budget"] - design["suffix_steps"])
    out.update(
        file=str((path / "result.json").resolve()),
        desired_hold_ticks=hold_dose,
        tool_wall_s=sum(c.get("wall_s", 0.0) for c in tools),
        perception_tool_wall_s=sum(
            c.get("wall_s", 0.0) for c in tools if c.get("name") in ("point", "segment")
        ),
        first_request=ids[0],
        outcome=row["success"],
        adapter_sha256=row["policy"].get("adapter_sha256"),
        teacher=row["teacher"],
        physical_steps_positive=int(row["option_ticks"] > 0),
        eef_delta_m=float(np.linalg.norm(t)),
        tracked_target_motion=int(verified_delta),
        nonhold_steps=nonhold,
        interventions_with_nonhold_commands=int(nonhold > 0),
        eef_net_motion_over_5mm=int(np.linalg.norm(t) > 0.005),
        programs=len(receipts),
        valid_calls=sum(r.get("call") is not None for r in receipts),
        accepted_calls=sum(bool(r["ok"]) for r in receipts),
        inference_s=sum(c.get("inference_s", 0.0) for c in calls),
        recovery_inference_s=sum(c.get("inference_s", 0.0) for c in calls if c["mode"] in ("AGENT", "LITE")),
        recovery_tokens=sum(c.get("tokens", 0) for c in calls),
        native_calls=sum(c["mode"] == "ACT" for c in calls),
        generation_calls=sum(c["mode"] in ("AGENT", "LITE") for c in calls),
        native_inference_s=sum(c.get("inference_s", 0.0) for c in calls if c["mode"] == "ACT"),
        official_suffix_result=row["success"],
    )
    return out


def inventory(args, cases, checkpoint, meta):
    buckets = defaultdict(lambda: defaultdict(list))
    duplicates, interrupted, missing, bad = [], [], [], []
    seen = set()
    recipes = defaultdict(set)
    for key, arm, fork, path, params, queue in attempt_paths(cases, args.queue_dir, args.branch_dir):
        if int(flag(params, "--option-steps", 32)) != args.option_steps:
            continue
        label = policy_label(
            arm, params, checkpoint, args.candidate_arm, args.geometries, args.perception_mode
        )
        if label is None or (args.reset_deployment and label not in {"candidate", "A0"}):
            continue
        f = path / "result.json"
        record = dict(instance=key[0], tick=key[1], arm=label, queue=queue.name, path=str(path))
        if not f.exists():
            aborted = path / "interrupted.json"
            if aborted.is_file():
                interrupted.append({**record, "error": read(aborted)["error"]})
            else:
                missing.append(record)
            continue
        try:
            row = audit_arm(f)
            metadata = read(path.parent / "invocation.json")
            if args.freeze:
                code = metadata.get("source_sha256", {})
                if not code or any(args.freeze["code_sha256"].get(name) != h for name, h in code.items()):
                    raise ValueError("The executed arm code differs from the pretest freeze")
            video_check(path / "episode.mp4", row["ticks"] + 1)
            if (
                row["arm"] != arm
                or (row["instance"], row["tick"]) != key
                or Path(row["fork"]).resolve() != fork.resolve()
                or (cases[key].get("base_task", row["original_task"]) != row["original_task"])
                or cases[key]["boundary"].get("stage", row["stage"]) != row["stage"]
                or cases[key].get("category", row["perturbation"]) != row["perturbation"]
                or cases[key].get("split", row["split"]) != row["split"]
                or metadata["instance"] != row["instance"]
                or Path(metadata["fork"]).resolve() != fork.resolve()
            ):
                raise ValueError("Queue, task enrollment and actual execution disagree")
            rec = None
            if label == "candidate" and (
                row["policy"].get("adapter_sha256") != meta["adapter_sha256"]
                or row["policy"].get("adapter_contract_sha256") != meta["contract_sha256"]
                or row["policy"].get("adapter_config_sha256") != meta["adapter_config_sha256"]
                or row["policy"].get("base_sha256") != meta["base_sha256"]
            ):
                raise ValueError("Candidate adapter or wire hash differs from the frozen checkpoint")
            if label == "A0" and row["policy"].get("adapter_sha256"):
                raise ValueError("Non-native reference")
            if label.startswith("A5:"):
                old = CFG["adapters"][label[3:]]
                if row["policy"].get("adapter_sha256") != old[1]:
                    raise ValueError("Full CaPtain checkpoint differs from its registered arm")
            if label.startswith("A3:"):
                rec = _recipe(row, metadata)
                if rec[0] != label[3:] or rec[3] != args.perception_mode:
                    raise ValueError("Actual geometry variant or sensor mode differs")
                sha_filter = args.geometries[rec[0]]
                if sha_filter is not None and not rec[1].startswith(sha_filter):
                    continue
            item = arm_summary(path, row)
            item.update(
                queue_file=str(queue.resolve()),
                queue_sha256=file_sha(queue),
                queue_mtime_ns=queue.stat().st_mtime_ns,
            )
            if item["first_request"] in seen:
                duplicates.append(record)
                continue
            seen.add(item["first_request"])
            if rec:
                recipes[label].add(rec)
            buckets[key][label].append(item)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            bad.append({**record, "error": str(exc)})
    for name, versions in recipes.items():
        if len(versions) > 1:
            raise ValueError(
                f"Mixed geometry implementations for {name}: {sorted(versions)}; specify variant@source-sha"
            )
    return buckets, {
        "invalid": bad,
        "interrupted": interrupted,
        "without_result_or_interruption": missing,
        "duplicated_trajectory_ids": duplicates,
        "geometry_implementations": {k: list(v)[0] for k, v in recipes.items()},
    }


def capture_dir(case, panel_file):
    if not case.get("capture_path"):
        return None
    path = Path(case["capture_path"])
    if not path.is_absolute():
        path = panel_file.parent / path
    return path.parent if path.name == "result.json" else path


def preceding_terminal(case, panel_file):
    """Verify the shared native prefix ended before any registered intervention could occur."""
    p = capture_dir(case, panel_file)
    if p is None or not (p / "result.json").is_file():
        return None
    r = read(p / "result.json")
    landmark = case["boundary"]["tick"]
    if r["ticks"] > landmark or r.get("live_boundary_archive", {}).get(str(landmark)) != "unreached":
        return None
    if (
        r["instance"] != case["instance"]
        or r["baseline"] != "B0"
        or r["start_tick"] != 0
        or r["reason"] not in ("success", "tick_budget", "wall_budget")
        or bool(r["success"]) != bool(r["official_final_success"])
        or r.get("interventions", 0)
        or (r["reason"] == "wall_budget" and r["elapsed_s"] < r["wall_budget_s"])
        or (r["reason"] == "tick_budget" and r["ticks"] != r["tick_budget"])
        or not r["initial_state_hash"]
        or not math.isfinite(r["wall_s"])
        or r["wall_s"] < 0
    ):
        raise ValueError("Invalid common pre-intervention terminal episode")
    video_check(p / "episode.mp4", r["ticks"] + 1)
    rows = lines(p / "episode.jsonl")
    actions = [v["action"] for v in rows if "action" in v]
    if len(actions) != r["ticks"] or np.shape(actions) != (r["ticks"], 7):
        raise ValueError("Missing shared prefix controls")
    return dict(
        file=str((p / "result.json").resolve()),
        outcome=r["success"],
        success=r["success"],
        wall_s=r["wall_s"],
        end_to_end_s=r["wall_s"],
        option_ticks=0,
        suffix_ticks=0,
        option_calls=0,
        physical_steps_positive=0,
        tracked_target_motion=0,
        nonhold_steps=0,
        interventions_with_nonhold_commands=0,
        eef_net_motion_over_5mm=0,
        programs=0,
        valid_calls=0,
        accepted_calls=0,
        option_wall_s=0.0,
        inference_s=sum(c.get("inference_s", 0.0) for c in r["policy_calls"]),
        recovery_inference_s=0.0,
        native_inference_s=sum(c.get("inference_s", 0.0) for c in r["policy_calls"]),
        recovery_tokens=0,
        native_calls=sum(c["mode"] == "ACT" for c in r["policy_calls"]),
        generation_calls=0,
        tool_wall_s=0.0,
        perception_tool_wall_s=0.0,
        shared_prefix=True,
    )


def same_start(left, right):
    if left.get("shared_prefix"):
        return left == right
    return all(left[k] == right[k] for k in MATCH)


def assemble(args, cases, buckets, audit):
    states = []
    used_state_hashes = set()
    for key, case in cases.items():
        state = dict(
            instance=key[0],
            tick=key[1],
            category=case.get("category"),
            split=case.get("split"),
            original=case.get("base_task"),
            suite=case.get("suite", key[0].split("/")[0]),
            prefix_wall_s=case.get("prefix_wall_s"),
            arms={},
            repeats={},
            mismatches=[],
        )
        if state["original"] and not state["split"]:
            state["split"] = split_for(state["suite"], state["original"])
        states.append(state)
        if key[1] is None:
            state["reachability"] = "no_eligible_boundary"
            continue
        available = buckets[key]
        state["reachability"] = "verified_branch" if available else "no_verified_branch"
        if not available:
            capture = capture_dir(case, args.panel)
            if capture:
                if (capture / "task.json").is_file():
                    spec = read(capture / "task.json")
                    if f"{spec['suite']}/{spec['instance_id']}" != key[0]:
                        raise ValueError("Capture path points to a different registered instance")
                    state.update(
                        suite=spec["suite"],
                        original=spec["original_task"],
                        category=spec["category"],
                        split=split_for(spec["suite"], spec["original_task"]),
                    )
                if (capture / "result.json").is_file():
                    source = read(capture / "result.json")
                    state["capture_landmark_status"] = source.get("live_boundary_archive", {}).get(
                        str(key[1])
                    )
                    if state["capture_landmark_status"] == "saved":
                        state["reachability"] = "captured_without_verified_branch"
            try:
                early = None if args.reset_deployment else preceding_terminal(case, args.panel)
            except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
                audit["invalid"].append(
                    {"instance": key[0], "tick": key[1], "arm": "shared_prefix", "error": str(exc)}
                )
                early = None
            if early:
                if args.population == "enriched":
                    state["reachability"] = "verified_terminal_before_enriched_landmark"
                    state["shared_terminal_result"] = early
                    continue
                state["early_shared_terminal"] = True
                state["reachability"] = "verified_common_prefix_terminal"
                state["arms"] = {
                    k: early for k in ["candidate", "A0", "A1", "A2", *("A3:" + g for g in args.geometries)]
                }
            continue
        for label, trials in available.items():
            if label == "matched_hold":
                candidates = available.get("candidate", [])
                target = candidates[0]["option_ticks"] if candidates else None
                state["other_hold_durations"] = [
                    {"file": t["file"], "intended": t["desired_hold_ticks"], "success": t["success"]}
                    for t in trials
                    if t["desired_hold_ticks"] != target
                ]
                trials = [t for t in trials if t["desired_hold_ticks"] == target]
                if not trials:
                    continue
            state["arms"][label] = trials[0]
            state["repeats"][label] = [
                dict(
                    file=t["file"],
                    matched=same_start(trials[0], t),
                    success=t["success"],
                    option_ticks=t["option_ticks"],
                    first_request=t["first_request"],
                    adapter_sha256=t["adapter_sha256"],
                    teacher=t["teacher"],
                )
                for t in trials[1:]
            ]
        reference = state["arms"].get("candidate") or state["arms"].get("A0")
        if reference:
            if reference["state_hash"] in used_state_hashes:
                raise ValueError("One measured state was enrolled under multiple keys")
            used_state_hashes.add(reference["state_hash"])
            state["state_hash"] = reference["state_hash"]
            state["mismatches"] = [k for k, t in state["arms"].items() if not same_start(t, reference)]
        # Exact case metadata for manifests containing just the key, tick and capture path.
        if not state["arms"]:
            continue
        first = next(iter(state["arms"].values()))
        row = read(Path(first["file"]))
        state.update(
            suite=row["suite"],
            original=row["original_task"],
            category=row["perturbation"],
            split=row["split"],
        )
        capture = capture_dir(case, args.panel)
        if capture and (capture / "result.json").is_file():
            parent = read(capture / "result.json")
            mark = str(key[1])
            if parent["instance"] != key[0] or parent["baseline"] != "B0":
                raise ValueError("Measured prefix time belongs to a different episode")
            elapsed = parent.get("live_prefix_wall_s", {}).get(mark)
            if elapsed is not None:
                if (
                    parent["live_boundary_archive"].get(mark) != "saved"
                    or (capture / "live-forks" / mark).resolve() != Path(row["fork"]).resolve()
                ):
                    raise ValueError("Measured prefix time does not belong to the scored live snapshot")
                state["prefix_wall_s"] = elapsed
        if state["prefix_wall_s"] is not None and (
            not math.isfinite(state["prefix_wall_s"]) or state["prefix_wall_s"] < 0
        ):
            raise ValueError("Invalid measured prefix time")
        if state["prefix_wall_s"] is None:
            state["prefix_wall_s_inferred_control_loop"] = max(0, CFG["wall_budget_s"] - row["wall_budget_s"])
    return states


def training_exposure(checkpoint, states, population):
    config = read(checkpoint.parent / "config.json")
    data = Path(config["data"])
    groups, ids = {}, {}
    for name in ("train", "dev"):
        source = data / f"{name}.jsonl"
        if file_sha(source) != config["source_sha256"][source.name]:
            raise ValueError("Offline supervision changed after fitting the evaluated checkpoint")
        rows = lines(source)
        if len(rows) != config[f"{name}_rows"]:
            raise ValueError("Fit record and offline supervision count differ")
        groups[name] = set()
        ids[name] = set()
        for row in rows:
            key = (row["suite"], row["original_task"])
            if row["split"] != name or split_for(*key) != name:
                raise ValueError("Fit data leak across registered original-task groups")
            groups[name].add(key)
            ids[name].add(row["state_id"])
    for s in states:
        key = (s["suite"], s["original"])
        s["exposure"] = "outside_offline_supervision_groups"
        for name in ("train", "dev"):
            if key in groups[name]:
                s["exposure"] = (
                    "exact_" + name + "_state"
                    if s.get("state_hash") in ids[name]
                    else name + "_original_task"
                )
        if population in {"natural", "enriched"} and (
            s["split"] != "test" or key in groups["train"] | groups["dev"]
        ):
            raise ValueError("Independent test group overlaps the offline supervision")
    return {
        "fit_data": str(data),
        "sha256": config["source_sha256"],
        "group_counts": {k: len(v) for k, v in groups.items()},
        "state_counts": {k: len(v) for k, v in ids.items()},
        "panel_exposure": dict(Counter(s["exposure"] for s in states)),
    }


def exact_interval(plus, minus, n, alpha=0.05):
    # Simultaneous (Bonferroni) two-sided exact marginals for the two discordances.
    def bounds(k):
        return (
            0.0 if k == 0 else float(beta.ppf(alpha / 4, k, n - k + 1)),
            1.0 if k == n else float(beta.ppf(1 - alpha / 4, k + 1, n - k)),
        )

    pl, pu = bounds(plus)
    ml, mu = bounds(minus)
    return [max(-1.0, pl - mu), min(1.0, pu - ml)]


def paired_effect(pairs, enrolled_count, *, cluster=True):
    if not pairs:
        return {"n": 0, "unpaired": enrolled_count}
    signs = np.array([int(a) - int(b) for a, b, _ in pairs])
    n = len(signs)
    good = int((signs > 0).sum())
    bad = int((signs < 0).sum())
    missing = enrolled_count - n
    result = dict(
        n=n,
        unpaired=missing,
        candidate_success=sum(int(a) for a, _, _ in pairs),
        comparator_success=sum(int(b) for _, b, _ in pairs),
        rescues=good,
        broken=bad,
        net_count=good - bad,
        net_difference=(good - bad) / n,
        exact95=exact_interval(good, bad, n),
        missing_outcome_bounds=[
            (good - bad - missing) / enrolled_count,
            (good - bad + missing) / enrolled_count,
        ],
    )
    if not cluster:
        return result
    by_task = defaultdict(list)
    for (_, _, row), v in zip(pairs, signs):
        by_task[(row["suite"], row["original"])].append(v)
    group_values = list(by_task.values())
    result["original_tasks"] = len(by_task)
    if len(by_task) > 1:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        ix = rng.integers(len(group_values), size=(10000, len(group_values)))
        totals = np.array([sum(v) for v in group_values])
        ns = np.array([len(v) for v in group_values])
        samples = totals[ix].sum(axis=1) / ns[ix].sum(axis=1)
        result["task_cluster_bootstrap95"] = np.quantile(samples, [0.025, 0.975]).tolist()
        leave_out = (sum(totals) - totals) / (sum(ns) - ns)
        result["leave_one_original_out_range"] = [float(leave_out.min()), float(leave_out.max())]
    return result


def planning(discordance=0.1, gain=0.05):
    if not 0 < gain <= discordance <= 1:
        raise ValueError("Target gain cannot exceed the discordance probability")
    n = math.ceil(
        (norm.ppf(0.975) * math.sqrt(discordance) + norm.ppf(0.8) * math.sqrt(discordance - gain**2)) ** 2
        / gain**2
    )
    return dict(
        assumed_discordance=discordance,
        target_absolute_gain=gain,
        independent_pairs=n,
        example_cluster_size=2,
        example_intracluster_correlation=0.1,
        cluster_adjusted_illustration=math.ceil(n * 1.1),
    )


def compare_set(states, comparators):
    result = {}
    totals = defaultdict(int)
    groups = defaultdict(lambda: defaultdict(list))
    for s in states:
        for axis in ("split", "category", "original", "exposure"):
            group = s["suite"] + "/" + str(s[axis]) if axis == "original" else str(s.get(axis))
            totals[(axis, group)] += 1
        a = s["arms"]
        c = a.get("candidate")
        if not c or not all(k in a and same_start(c, a[k]) for k in comparators):
            continue
        endpoint = (c["success"], any(a[k]["success"] for k in comparators), s)
        groups["overall"]["all"].append(endpoint)
        for axis in ("split", "category", "original", "exposure"):
            group = s["suite"] + "/" + str(s[axis]) if axis == "original" else str(s.get(axis))
            groups[axis][group].append(endpoint)
    matched = groups["overall"]["all"]
    result["overall"] = paired_effect(matched, len(states))
    if len(comparators) == 1 and matched:
        label = comparators[0]
        data = [(s["arms"]["candidate"], s["arms"][label], s) for _, _, s in matched]

        def paired_costs(key):
            ca = sum(c[key] for c, _, _ in data)
            co = sum(b[key] for _, b, _ in data)
            return dict(candidate=ca, comparator=co, difference=ca - co)

        result["matched_costs"] = {
            k: paired_costs(k)
            for k in (
                "wall_s",
                "end_to_end_s",
                "option_wall_s",
                "inference_s",
                "recovery_inference_s",
                "recovery_tokens",
                "option_ticks",
            )
        }
        end_to_end = [
            (c["wall_s"], b["wall_s"], 0.0 if c.get("shared_prefix") else s["prefix_wall_s"])
            for c, b, s in data
            if c.get("shared_prefix") or s["prefix_wall_s"] is not None
        ]
        result["matched_costs"]["measured_prefix_plus_control_loop"] = {
            "n": len(end_to_end),
            "candidate_s": sum(c + p for c, _, p in end_to_end) if end_to_end else None,
            "comparator_s": sum(b + p for _, b, p in end_to_end) if end_to_end else None,
        }
    for axis in ("split", "category", "original", "exposure"):
        result[axis] = {
            k: paired_effect(groups[axis][k], t, cluster=False)
            for (name, k), t in totals.items()
            if name == axis
        }
    return result


def costs(states, label):
    items = [(s, s["arms"][label]) for s in states if label in s["arms"]]
    if not items:
        return {"n": 0}
    metrics = (
        "wall_s",
        "end_to_end_s",
        "option_ticks",
        "option_calls",
        "physical_steps_positive",
        "tracked_target_motion",
        "nonhold_steps",
        "interventions_with_nonhold_commands",
        "eef_net_motion_over_5mm",
        "programs",
        "valid_calls",
        "accepted_calls",
        "option_wall_s",
        "inference_s",
        "native_inference_s",
        "recovery_inference_s",
        "native_calls",
        "generation_calls",
        "recovery_tokens",
        "tool_wall_s",
        "perception_tool_wall_s",
    )
    result = {k: sum(item[k] for _, item in items) for k in metrics}
    full_costs = [
        item["wall_s"] if item.get("shared_prefix") else s["prefix_wall_s"] + item["wall_s"]
        for s, item in items
        if item.get("shared_prefix") or s["prefix_wall_s"] is not None
    ]
    result.update(
        n=len(items),
        successes=sum(row["success"] for _, row in items),
        mid_option_with_physical_steps_and_native_suffix=sum(
            s["tick"] > 0 and row["option_ticks"] > 0 and row.get("suffix_ticks", 0) > 0 for s, row in items
        ),
        known_prefix_plus_branch_times=len(full_costs),
        measured_prefix_plus_branch_wall_s=sum(full_costs) if full_costs else None,
    )
    return result


def summarize(states, geometries, reset_deployment=False):
    cheap = ["A0"] if reset_deployment else ["A0", "A1", "A2", *("A3:" + name for name in geometries)]
    additional = [] if reset_deployment else ["A5:recovery", "A5:normal", "TA", "matched_hold"]
    comparators = {k: compare_set(states, [k]) for k in cheap + additional}
    full = [
        s
        for s in states
        if "candidate" in s["arms"]
        and all(k in s["arms"] and same_start(s["arms"]["candidate"], s["arms"][k]) for k in cheap)
    ]
    if full:
        scores = {k: sum(bool(s["arms"][k]["success"]) for s in full) for k in cheap}
        tied = [k for k, v in scores.items() if v == max(scores.values())]
        # A predeclared order only breaks equal success counts. Report every tied label.
        best = compare_set(full, [tied[0]])["overall"]
        # The selected single baseline depends on outcomes. Cover all baseline differences
        # simultaneously before taking the minimum to bound performance against the best.
        simultaneous = []
        for baseline in cheap:
            pairs = [(s["arms"]["candidate"]["success"], s["arms"][baseline]["success"]) for s in full]
            plus = sum(a and not b for a, b in pairs)
            minus = sum(b and not a for a, b in pairs)
            simultaneous.append(exact_interval(plus, minus, len(full), alpha=0.05 / len(cheap)))
        min_ci = [min(ci[0] for ci in simultaneous), min(ci[1] for ci in simultaneous)]
    else:
        scores = {}
        tied = []
        best = {"n": 0}
        min_ci = None
    reviewed = []
    for s in [] if reset_deployment else full:
        a = s["arms"]
        c = a["candidate"]
        if not (c["success"] and not any(a[k]["success"] for k in cheap)):
            continue
        holds = [
            a[k]
            for k in ("A1", "matched_hold")
            if k in a and same_start(a[k], c) and a[k]["desired_hold_ticks"] == c["option_ticks"]
        ]
        repeats = [
            q
            for q in s["repeats"].get("candidate", [])
            if q["matched"] and q["adapter_sha256"] == c["adapter_sha256"]
        ]
        reviewed.append(
            dict(
                instance=s["instance"],
                tick=s["tick"],
                physical_ticks=c["option_ticks"],
                object_tracking_evidence=c["tracked_target_motion"],
                matched_dose_hold=len(holds),
                matched_dose_hold_success=[h["success"] for h in holds],
                independent_same_state_candidate_repeats=repeats,
                file=c["file"],
                status="needs physical video review, matched hold and reproducible exclusive success",
            )
        )
    return dict(
        reachability=dict(Counter(s["reachability"] for s in states)),
        paired_comparisons=comparators,
        oracle_best_cheap_each_state=compare_set(states, cheap),
        strongest_single_on_common_support=dict(
            n=len(full),
            success_counts=scores,
            tied_strongest=tied,
            effect=best,
            simultaneous95_for_best_single=min_ci,
        ),
        exclusive_outcomes_for_review=reviewed,
        cost_by_arm={k: costs(states, k) for k in ["candidate", *cheap, "A5:recovery", "A5:normal", "TA"]},
    )


def verify_freeze(args, panel, meta):
    if args.population == "panel":
        return None
    folder = args.study / "final"
    freeze = read(folder / "model-freeze.json")
    index = read(folder / "panels.json")
    digest = file_sha(folder / "model-freeze.json")
    if (
        panel.get("panel") != args.population
        or panel.get("freeze_sha256") != digest
        or index["freeze_sha256"] != digest
        or index["sealed_sha256"] != panel["sealed_sha256"]
        or index["files_sha256"].get(args.panel.name) != file_sha(args.panel)
        or freeze["student"]["identity"]["adapter_sha256"] != meta["adapter_sha256"]
        or freeze["budget"]["option_steps"] != args.option_steps
        or freeze["perception_mode"] != args.perception_mode
        or set(args.geometries) != {freeze["teacher"]}
    ):
        raise ValueError(
            "Panel, checkpoint, dose, geometry or perception differs from the selected test freeze"
        )
    return freeze


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--queue-dir", type=Path, help="Registered batch JSONs, default STUDY/queues")
    p.add_argument("--branch-dir", type=Path, help="Executed batches, default STUDY/forks")
    p.add_argument(
        "--reset-deployment",
        action="store_true",
        help="Use both native and shared-checkpoint A0 from each enrolled natural reset",
    )
    p.add_argument(
        "--panel", type=Path, required=True, help="Frozen manifest with cases and recorded landmarks"
    )
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--perception-mode", choices=("primary", "crossview"), default="primary")
    p.add_argument(
        "--candidate-arm",
        choices=("A0", "A4"),
        default="A4",
        help="A4 forced student or A0 shared-checkpoint default ACT",
    )
    p.add_argument(
        "--geometry",
        action="append",
        help="Comparable primary-camera variant, optionally name@SHA prefix; repeat for fixed recipes",
    )
    p.add_argument("--population", choices=("panel", "natural", "enriched"), default="panel")
    p.add_argument("--option-steps", choices=(32, 64, 128), type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    args.study = args.study.resolve()
    if args.reset_deployment and args.candidate_arm != "A0":
        p.error("--reset-deployment applies to a default ACT checkpoint")
    args.queue_dir = (args.queue_dir or args.study / "queues").resolve()
    args.branch_dir = (args.branch_dir or args.study / "forks").resolve()
    args.geometries = {}
    for item in args.geometry or ["short"]:
        name, _, sha = item.partition("@")
        if (
            name in args.geometries
            or not re.fullmatch(r"[a-z][a-z0-9_-]*", name)
            or (sha and not re.fullmatch(r"[a-f0-9]{8,64}", sha))
        ):
            p.error("Specify distinct recorded geometry variants and 8–64 SHA digits if versioning")
        args.geometries[name] = sha or None
    panel = read(args.panel)
    cases = enrolled(panel, reset=args.reset_deployment)
    ck = args.checkpoint.resolve()
    metadata = read(ck / "lite.json")
    if (
        file_sha(ck / "adapter_model.safetensors") != metadata["adapter_sha256"]
        or file_sha(ck / "adapter_config.json") != metadata["adapter_config_sha256"]
    ):
        raise ValueError("Frozen checkpoint digest mismatch")
    args.freeze = verify_freeze(args, panel, metadata)
    buckets, audit = inventory(args, cases, ck, metadata)
    states = assemble(args, cases, buckets, audit)
    exposure = training_exposure(ck, states, args.population)
    results = summarize(states, args.geometries, args.reset_deployment)
    contract = {
        "version": "plus-lite-paired-effects-v1",
        "population": args.population,
        "panel": str(args.panel.resolve()),
        "panel_sha256": file_sha(args.panel),
        "checkpoint": str(ck),
        "adapter_sha256": metadata["adapter_sha256"],
        "candidate_arm": args.candidate_arm,
        "default_from_reset": args.reset_deployment,
        "queue_dir": str(args.queue_dir),
        "branch_dir": str(args.branch_dir),
        "option_steps": args.option_steps,
        "geometry": args.geometries,
        "perception_mode": args.perception_mode,
        "freeze_sha256": panel.get("freeze_sha256"),
        "primary": "First valid registered attempt per treatment and enrolled state in queue creation order; every repeat and interruption is listed. Score only identically verified state, design and native proposal.",
        "estimands": "Pairwise effects use all matched pairs for that control. Strongest single cheap policy and per-state oracle use the common support of all listed cheap policies. TA and A5 are descriptive comparators only.",
        "inference": "Separate conservative 95% intervals per contrast assume independent pairs; Bonferroni combines exact Clopper-Pearson marginal intervals for rescues and harms. Cluster sensitivity resamples original tasks 10,000 times, weighting by observed state counts, seed 20261120. Degenerate cluster intervals with no discordances give no evidence of precise equivalence.",
        "time": "wall_s is the measured branch control loop; end_to_end_s also includes reconstruction and recorder finalization. Prefix-plus-branch is reported only for measured prefix times. Model inference seconds overlap across concurrent requests and do not measure leased GPU-hours.",
        "sample_size_basis": "Two-sided alpha .05, power .8, normal approximation to a paired binary contrast with stated discordance and target gain. Effective size depends on task correlation and valid fork yield.",
    }
    write_json(
        args.out,
        dict(
            contract=contract,
            enrolled=len(states),
            arms_audit=audit,
            offline_supervision=exposure,
            states=states,
            results=results,
            planning=[planning(0.10, 0.05), planning(0.20, 0.05), planning(0.20, 0.10)],
        ),
    )
    print(
        json.dumps(
            {
                "enrolled": len(states),
                "candidate": results["cost_by_arm"]["candidate"],
                "vs_A0": results["paired_comparisons"]["A0"]["overall"],
                "strongest_single": results["strongest_single_on_common_support"],
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
