"""Queue at most one technical retry of each interrupted, unscored final fork treatment."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json
import os
from pathlib import Path
import re
import time

from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, policy_identity
from rua_dualmode.libero.benchmark.libero_plus.rpc import PolicyError, SCHEMA, Transport
from rua_dualmode.libero.evaluation.lite_final_design import FREEZE, GROUP, check_freeze, enqueue_module, lane_parts, load_panels, queue_job, read, record, snapshot_valid
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.lite import design

PRIMARY = re.compile(r"final-(natural|enriched)-(controls|forced|reset-native|reset-default)-(0[0-7])")
ARMS = {"controls": ("A0", "A1", "A2", "A3"), "forced": ("A4",), "reset-native": ("A0",), "reset-default": ("A0",)}


def arguments(frozen, treatment):
    args = ["--arms", *ARMS[treatment]]
    if treatment == "forced":
        args.extend(["--lite-checkpoint", frozen["student"]["checkpoint"]])
    if treatment == "reset-default":
        args.extend(["--act-checkpoint", frozen["student"]["checkpoint"]])
    b = frozen["budget"]
    return args + [
        "--teacher",
        frozen["teacher"],
        "--perception-mode",
        frozen["perception_mode"],
        "--option-steps",
        str(b["option_steps"]),
        "--program-calls",
        str(b["program_calls"]),
        "--suffix-steps",
        str(b["suffix_steps"]),
        "--replan-steps",
        str(b["replan_steps"]),
    ]


def treatment_key(fork, arm, args):
    def flag(name, default):
        return args[args.index(name) + 1] if name in args else default

    checkpoint = (
        flag("--act-checkpoint", None) if arm == "A0" else flag("--lite-checkpoint", None) if arm == "A4" else None
    )
    return (
        str(Path(fork).resolve()),
        arm,
        str(Path(checkpoint).resolve()) if checkpoint else None,
        flag("--teacher", "geometry") if arm == "A3" else None,
        flag("--perception-mode", "primary") if arm in {"A3", "A4"} else None,
        flag("--hold-steps", None) if arm == "A1" else None,
        tuple(
            flag(k, default)
            for k, default in (
                ("--option-steps", "32"),
                ("--program-calls", "8"),
                ("--suffix-steps", "8"),
                ("--replan-steps", "2"),
            )
        ),
    )


def registered_attempts(study, allowed_forks):
    """Look up paths only. An alternate registered attempt consumes the single retry."""
    prior = defaultdict(set)
    for index in sorted((study / "queues").glob("*.json")):
        for row in read(index):
            if row["fork"] not in allowed_forks:
                continue
            args = row["args"]
            for arm in args[args.index("--arms") + 1 :]:
                if arm.startswith("--"):
                    break
                prior[treatment_key(row["fork"], arm, args)].add(index.stem)
    return prior


def technical_evidence(path, arm, instance, tick, expected):
    """An original scored artifact is final irrespective of its contents."""
    if (path / "result.json").exists():
        return "already_scored", None
    why = path / "interrupted.json"
    if not why.is_file():
        return "no_arm_interruption_receipt", None
    event = read(why)
    if (
        not isinstance(event.get("error"), str)
        or not event["error"].strip()
        or (event.get("arm"), event.get("instance"), event.get("tick"), event.get("start_hash"))
        != (arm, instance, tick, expected["start_hash"])
    ):
        return "unmatched_interruption_receipt", None
    if not (path / "design.json").is_file() or read(path / "design.json") != expected:
        return "unmatched_original_design", None
    error = event["error"].lower()
    if (path / "executed_actions.npy").exists():
        return "trajectory_already_finalized", None
    if any(
        key in error
        for key in (
            "episode deadline",
            "policydeadline",
            "terminal predicate",
            "task horizon or exceeded",
            "do not account for all ticks",
            "permit scope",
            "execution_authorization",
        )
    ):
        return "scoring_or_contract_error", None
    if (
        not (path / "restore-proof.json").exists()
        and not (path / "native_start.npy").exists()
        and not (path / "ticks.jsonl").exists()
    ):
        phase = "before_verified_restoration"
    elif "transport exhausted" in error or any(
        word in error
        for word in (
            "connection refused",
            "connection reset by peer",
            "broken pipe",
            "remote end closed connection",
            "cuda out of memory",
            "egl_bad_alloc",
        )
    ):
        phase = "documented_infrastructure_failure"
    else:
        return "unclassified_interruption", None
    return "eligible", {
        "phase": phase,
        "error": event["error"],
        "path": str(why),
        "receipt_sha256": file_sha256(why),
        "design_sha256": fingerprint(expected),
        "start_hash": expected["start_hash"],
        "fork_manifest_sha256": expected["fork_manifest_sha256"],
    }


def terminal_marker(study, reg):
    slug, lane = reg["job"]["slug"], reg["lane"]
    lane_parts(lane)
    q = study / "services" / ("gpu" + lane) / "queue"
    if any((q / (slug + ext)).exists() for ext in (".job", ".active")):
        return None
    markers = [f for ext in (".done", ".failed") if (f := q / (slug + ext)).is_file()]
    if len(markers) > 1:
        raise ValueError(f"Ambiguous terminal markers for {slug}")
    return next(iter(markers), None)


def inventory(study, frozen, panels):
    registered = study / "final/dispatch"
    forks = {
        r[field]
        for rows in panels.values()
        for r in rows
        for field in ("fork_path", "reset_fork_path")
        if r.get(field)
    }
    attempts = registered_attempts(study, forks)
    records, pending = [], []
    for source in sorted(registered.glob("*.json")):
        match = PRIMARY.fullmatch(source.stem)
        if not match:
            continue
        panel, kind, shard = match.groups()
        reg = read(source)
        original, slug = reg["job"], source.stem
        if (
            original["slug"] != slug
            or original["kind"] != "lite_batch"
            or original["args"] != arguments(frozen, kind)
        ):
            raise ValueError(f"Original treatment differs from the model freeze: {source}")
        marker = terminal_marker(study, reg)
        if marker is None:
            pending.append(slug)
            continue
        index = study / "queues" / (slug + ".json")
        requested = [
            {
                "name": r["instance"].replace("/", "-") + "-" + Path(r["fork"]).name,
                "fork": r["fork"],
                "args": original["args"],
            }
            for r in original["cases"]
        ]
        expected_command = {
            "kind": "lite_batch",
            "out": str(study / "forks" / slug),
            "args": ["--cases", str(index), "--workers", str(reg["workers"])],
        }
        if read(marker) != expected_command or read(index) != requested:
            raise ValueError(f"Terminal job and enrolled case index do not match: {slug}")
        rows = panels[panel][int(shard) * GROUP : (int(shard) + 1) * GROUP]
        by_instance = {r["instance"]: r for r in rows}
        source_evidence = {
            "source_job": slug,
            "terminal_marker": str(marker),
            "source_lane": reg["lane"],
            "source_workers": reg["workers"],
            "registered_sha256": file_sha256(source),
            "source_index_sha256": file_sha256(index),
        }
        for request, sent in zip(original["cases"], requested):
            key = request["instance"]
            row = by_instance[key]
            reset = kind.startswith("reset-")
            fork = Path(request["fork"])
            tick = 0 if reset else row["boundary"]["tick"]
            if str(fork) != row["reset_fork_path" if reset else "fork_path"] or not snapshot_valid(
                fork, row, tick
            ):
                raise ValueError(f"Changed enrolled physical snapshot: {fork}")
            meta = read(fork / "fork.json")
            expected = design(meta, frozen["student"]["identity"], **frozen["budget"])
            cap = read(registered / (row["capture_batch"] + ".json"))
            if cap["job"]["kind"] != "eval" or cap["job"]["slug"] != row["capture_batch"]:
                raise ValueError("Unknown original capture GPU")
            for arm in ARMS[kind]:
                branch = study / "forks" / slug / sent["name"] / arm
                status, evidence = technical_evidence(branch, arm, key, tick, expected)
                if status == "eligible":
                    receipt = branch.parent / "invocation.json"
                    launched = read(receipt)
                    hashes = launched.get("source_sha256") or {}
                    if (
                        launched.get("instance") != key
                        or launched.get("fork") != str(fork.resolve())
                        or launched.get("arms") != list(ARMS[kind])
                        or not hashes
                        or any(frozen["code_sha256"].get(f) != h for f, h in hashes.items())
                    ):
                        raise ValueError(f"Interrupted arm does not match the frozen invocation: {receipt}")
                    evidence["original_invocation_sha256"] = file_sha256(receipt)
                others = attempts[treatment_key(fork, arm, original["args"])] - {slug}
                if status == "eligible" and others:
                    status = "previous_supplement_registered"
                records.append(
                    {
                        **source_evidence,
                        "instance": key,
                        "tick": tick,
                        "arm": arm,
                        "kind": kind,
                        "fork": str(fork),
                        "capture_lane": cap["lane"],
                        "source_branch": str(branch),
                        "status": status,
                        "evidence": evidence,
                        "other_registrations": sorted(others),
                    }
                )
    return records, pending


def live_lanes(study, names, expected):
    """Verify the actual lease supervisor, its queue, and the incarnation of its loopback service."""
    active = []
    for name in names:
        gpu, _ = lane_parts(name)
        want = (study / "services" / ("gpu" + name) / "queue").resolve()
        matches = []
        for ready in (study / "services").glob(f"gpu{gpu}*/ready.json"):
            hello = read(ready)
            if hello.get("gpu") != gpu or hello.get("hello", {}).get("identity") != expected:
                continue
            proc = Path("/proc") / str(hello["supervisor"])
            try:
                if proc.stat().st_uid != os.getuid():
                    continue
                cmd = (proc / "cmdline").read_bytes().split(b"\0")
                if os.fsencode(study / "lane.py") not in cmd:
                    continue
                env = (proc / "environ").read_bytes().split(b"\0")
                declared = next(
                    (os.fsdecode(v.split(b"=", 1)[1]) for v in env if v.startswith(b"PLUS_LANE_QUEUE=")), None
                )
                assigned = (
                    Path(declared).resolve()
                    if declared
                    else (study / "services" / f"gpu{gpu}" / "queue").resolve()
                )
                if (
                    assigned != want
                    or not want.is_dir()
                    or (ready.parent / "DRAIN").exists()
                    or (ready.parent / "STOP").exists()
                ):
                    continue
                # A leased lane holds the fd until all children end. This also rejects stale ready files.
                locked = any(
                    p.is_symlink() and os.path.basename(os.readlink(p)) == f"gpu-{gpu}.lock"
                    for p in (proc / "fd").iterdir()
                )
                if not locked:
                    continue
                version = Transport(hello["url"])("/version", None, 3)
            except (OSError, ValueError, PolicyError):
                continue
            if version.get("schema") == SCHEMA and version == hello["hello"]:
                matches.append(
                    {
                        "lane": name,
                        "gpu": gpu,
                        "url": hello["url"],
                        "incarnation": version["instance"],
                        "supervisor": hello["supervisor"],
                        "ready": str(ready),
                    }
                )
        if len(matches) != 1:
            raise ValueError(f"Expected one live, leased queue with the requested model identity: gpu{name}")
        active.extend(matches)
    return active


def choose_route(row, native, student):
    actor = student if row["kind"] in ("forced", "reset-default") else native
    if not actor:
        raise ValueError(f"No live policy lane for {row['kind']}")
    src_gpu = lane_parts(row["capture_lane"])[0]
    orig_gpu = lane_parts(row["source_lane"])[0]
    # Prefer the producing physical renderer. When it is not available, choose an
    # alternative lane of the actual policy role before returning to the first lane.
    render = next((s for s in native + student if s["gpu"] == src_gpu), None)
    if render is None:
        render = next((s for s in actor if s["gpu"] != orig_gpu), actor[0])
    policy = next((s for s in actor if s["lane"] == render["lane"]), actor[0])
    return render, policy


def plan_jobs(study, frozen, records, native, student):
    grouped = defaultdict(list)
    for row in records:
        if row["status"] == "eligible":
            grouped[(row["source_job"], row["arm"])].append(row)
    for (source, arm), rows in sorted(grouped.items()):
        # Each primary shard's cases came from just one capture shard / renderer.
        if len({r["capture_lane"] for r in rows}) != 1:
            raise ValueError(f"Mixed source capture lanes: {source}")
        render, actor = choose_route(rows[0], native, student)
        kind = rows[0]["kind"]
        args = arguments(frozen, kind)
        args = ["--arms", arm, *args[1 + len(ARMS[kind]) :]]
        if actor["lane"] != render["lane"]:
            # lite_batch supplies the lane default first. The explicitly logged
            # per-case --rpc-url selects the verified actor when running on another renderer.
            args += ["--lite-rpc-url" if arm == "A4" else "--rpc-url", actor["url"]]
        slug = "final-technical-" + source.removeprefix("final-") + "-" + arm
        job = {
            "slug": slug,
            "kind": "lite_batch",
            "args": args,
            "cases": [{"instance": row["instance"], "fork": row["fork"]} for row in rows],
        }
        yield {
            "job": job,
            "renderer": render,
            "actor": actor,
            "originals": rows,
            "freeze_sha256": file_sha256(study / "final" / FREEZE),
        }


def process(study, submit, native_names, student_names, workers):
    folder = study / "final"
    frozen = check_freeze(study)
    panels = load_panels(study, frozen)
    rows, pending = inventory(study, frozen, panels)
    audit = {
        "registered_states": {k: len(v) for k, v in panels.items()},
        "pending_primary_jobs": pending,
        "arm_counts": dict(Counter(r["status"] for r in rows)),
    }
    if not submit:
        return {**audit, "eligible": [r for r in rows if r["status"] == "eligible"]}
    if (study / "STOP").exists():
        raise RuntimeError("Study is stopped")
    native = live_lanes(study, native_names, policy_identity("native"))
    student = live_lanes(study, student_names, frozen["student"]["identity"])
    from_enqueue = enqueue_module(study).submit
    plans = folder / "technical-retries"
    written = 0
    # Records are published before enqueue. Resume a partially committed enqueue
    # using its immutable plan; a consumed .done/.failed marker always ends that retry.
    plans.mkdir(exist_ok=True)
    for plan in plan_jobs(study, frozen, rows, native, student):
        dest = plans / (plan["job"]["slug"] + ".json")
        if not dest.exists():
            record(dest, plan)
    by_key = {(r["source_job"], r["instance"], r["arm"]): r for r in rows}
    for path in sorted(plans.glob("final-technical-*.json")):
        plan = read(path)
        job = plan["job"]
        slug = job["slug"]
        if plan["freeze_sha256"] != file_sha256(folder / FREEZE):
            raise ValueError("Retry belongs to an earlier model freeze")
        lane = plan["renderer"]["lane"]
        q = study / "services" / ("gpu" + lane) / "queue"
        if any((q / (slug + ext)).exists() for ext in (".job", ".active", ".done", ".failed")):
            continue
        # Includes the narrow crash window after writing the canonical case index.
        for old in plan["originals"]:
            now = by_key.get((old["source_job"], old["instance"], old["arm"]))
            if (
                now is None
                or now["status"] not in {"eligible", "previous_supplement_registered"}
                or set(now["other_registrations"]) - {slug}
                or now["evidence"] != old["evidence"]
                or now["registered_sha256"] != old["registered_sha256"]
            ):
                raise ValueError(
                    f"Original interruption changed before supplemental dispatch: {old['source_branch']}"
                )
        render = next((v for v in native + student if v["lane"] == lane), None)
        actor = next((v for v in native + student if v["lane"] == plan["actor"]["lane"]), None)
        if render is None or actor is None or actor["url"] != plan["actor"]["url"]:
            raise ValueError(f"Reserved renderer or frozen policy endpoint is unavailable before dispatch: {slug}")
        written += queue_job(study, job, lane, workers or plan["originals"][0]["source_workers"], from_enqueue)
    return {**audit, "newly_submitted": written}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--submit", action="store_true", help="Queue eligible supplemental arms on existing leases")
    p.add_argument("--native-lanes", nargs="+", default=[])
    p.add_argument("--student-lanes", nargs="+", default=[])
    p.add_argument("--workers", type=int, choices=range(1, 7), help="Defaults to the original worker count")
    p.add_argument(
        "--wait", action="store_true", help="Wait for currently registered primary jobs to reach terminal markers"
    )
    args = p.parse_args(argv)
    study = args.study.resolve(strict=True)
    if set(args.native_lanes) & set(args.student_lanes):
        p.error("The two policy identities require different queues")
    if not (study / "final" / FREEZE).is_file():
        raise FileNotFoundError("Final model has not been frozen")
    while True:
        with (study / "final/.planner.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            report = process(study, args.submit, args.native_lanes, args.student_lanes, args.workers)
        print(json.dumps(report, indent=2), flush=True)
        pending = report["pending_primary_jobs"]
        if not args.wait or not pending:
            return
        sources = [read(study / "final/dispatch" / (slug + ".json")) for slug in pending]
        while not any(terminal_marker(study, reg) for reg in sources):
            if (study / "STOP").exists():
                raise RuntimeError("Study is stopped")
            time.sleep(10)


if __name__ == "__main__":
    main()
