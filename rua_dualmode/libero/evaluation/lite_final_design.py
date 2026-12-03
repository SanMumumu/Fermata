"""Freeze the chosen Lite system, enroll its sealed panels once, then queue registered jobs."""
from rua_dualmode.paths import LIBERO_PKG

import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from rua_dualmode.libero.agent_harness.lite_units import contract_digest
from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, fingerprint
from rua_dualmode.libero.evaluation.serve_lite import lite_identity
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for


def local_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# The system interpreter may also have the unrelated Hugging Face datasets package.
cohort_design = local_module("frozen_lite_cohort", LIBERO_PKG / "datasets/lite_cohort.py")
PANEL_KEYS = {"natural": "natural_from_reset", "enriched": "failure_enriched"}
LANDMARKS = (24, 40, 56)
GROUP = 8
PROTOCOL = "receipts/test-protocol-before-student-selection.json"
CODE = (
    "agent_harness/lite_recovery.py",
    "agent_harness/lite_wire.py",
    "agent_harness/libero_plus.py",
    "agent_harness/lite_teacher.py",
    "agent_harness/lite_teacher_clearance.py",
    "agent_harness/lite_teacher_dose.py",
    "agent_harness/lite_multiview.py",
    "evaluation/lite_fork.py",
    "evaluation/serve_lite.py",
    "state_forking/lite.py",
    "evaluation/eval_libero_plus_native.py",
    "datasets/lite_cohort.py",
    "evaluation/lite_final_design.py",
    "evaluation/lite_batch.py",
    "benchmark/libero_plus/episode.py",
    "state_forking/native.py",
    "state_forking/libero_plus.py",
)
FREEZE = "model-freeze.json"


def read(path):
    return json.loads(path.read_text())


def record(path, obj):
    """Atomically publish immutable content, including on a retry after a partial write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Previously registered contents differ: {path}")
        return
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(tmp, path)
            except FileExistsError:
                if read(path) != obj:
                    raise ValueError(f"Conflicting registration: {path}") from None
        finally:
            tmp.unlink(missing_ok=True)


def training_receipt(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    identity = lite_identity(checkpoint)
    meta = read(checkpoint / "lite.json")
    config = read(checkpoint.parent / "config.json")
    retention = read(checkpoint.parent / "retention.json")
    with (checkpoint.parent / "fit.jsonl").open() as stream:
        updates = [json.loads(line)["step"] for line in stream]
    if (
        meta["variant"] not in {"S2", "S3", "S4", "S5"}
        or config["variant"] != meta["variant"]
        or config["steps"] != meta["step"]
        or updates != list(range(1, meta["step"] + 1))
        or not updates
        or meta["contract_sha256"] != contract_digest(meta["variant"])
        or config["contract_sha256"] != meta["contract_sha256"]
        or config["base"]["base_sha256"] != meta["base_sha256"]
    ):
        raise ValueError("Selected Lite checkpoint has an incomplete or incompatible training record")
    files = {"adapter_model.safetensors": "adapter_sha256", "adapter_config.json": "adapter_config_sha256"}
    for file, key in files.items():
        if file_sha256(checkpoint / file) != identity[key]:
            raise ValueError(f"Selected adapter digest mismatch: {file}")
    retained = {
        (r["observation_sha256"], r["output"])
        for r in retention
        if r["equal"] is True and r["max_abs_diff"] == 0 and r["shape"] == [8, 7]
    }
    observations = {r["observation_sha256"] for r in retention}
    if (
        not observations
        or len(observations) != meta["retention_inputs"]
        or retained != {(obs, output) for obs in observations for output in ("normalized", "osc_pose")}
        or len(retention) != len(retained)
    ):
        raise ValueError("Selected checkpoint lacks exact normalized and OSC_POSE ACT retention")
    return {
        "checkpoint": str(checkpoint),
        "variant": meta["variant"],
        "step": meta["step"],
        "identity": identity,
        "training_sha256": {
            f: file_sha256(checkpoint.parent / f) for f in ("fit.jsonl", "config.json", "retention.json")
        },
        "metadata_sha256": file_sha256(checkpoint / "lite.json"),
        "retained_inputs": len(observations),
    }


def contract(study, checkpoint, evidence, g2_passed, dose, calls, suffix, perception):
    prereg, cohort = read(study / PROTOCOL), read(study / "cohort.json")
    if (
        cohort["seed"] != cohort_design.SEED
        or prereg["test_design_sha256"] != cohort["sealed_test_sha256"]
        or not re.fullmatch(r"[0-9a-f]{64}", cohort["sealed_test_sha256"])
    ):
        raise ValueError("Preregistration and original sealed-test commitment disagree")
    observed = {}
    for path in evidence:
        path = Path(path).resolve(strict=True)
        if path == (study / "sealed-test.json").resolve() or path.is_relative_to(study / "final"):
            raise ValueError("Freeze requires pretest selection evidence")
        observed[str(path)] = file_sha256(path)
    if not observed:
        raise ValueError("Supply evidence for the training/development selection")
    if (
        type(g2_passed) is not bool
        or dose not in (32, 64, 128)
        or not 1 <= calls <= 32
        or suffix < 8
        or perception not in {"primary", "crossview"}
    ):
        raise ValueError("Invalid frozen dose, perception or G2 decision")
    return {
        "version": "lite-final-v1",
        "sealed_sha256": cohort["sealed_test_sha256"],
        "preregistration_sha256": file_sha256(study / PROTOCOL),
        "student": training_receipt(checkpoint),
        "teacher": "short",
        "perception_mode": perception,
        "budget": {"option_steps": dose, "program_calls": calls, "suffix_steps": suffix, "replan_steps": 2},
        "g2_passed": g2_passed,
        "router": "default-act",
        "selection_evidence_sha256": observed,
        "natural_landmark_rule": "landmarks[int(order('natural-boundary',row)[:8],16)%3], landmarks=(24,40,56)",
        "enriched_boundary_rule": "choose_boundary(registered_row,'sealed-boundary')",
        "code_sha256": {f: file_sha256(ROOT / f) for f in CODE},
    }


def check_freeze(study):
    locked = read(study / "final" / FREEZE)
    b = locked["budget"]
    live = contract(
        study,
        locked["student"]["checkpoint"],
        locked["selection_evidence_sha256"],
        locked["g2_passed"],
        b["option_steps"],
        b["program_calls"],
        b["suffix_steps"],
        locked["perception_mode"],
    )
    if live != locked:
        raise ValueError("The checkpoint, decision, code or design changed since the model freeze")
    return locked


def landmark(panel, row):
    if panel == "natural":
        return {
            "tick": LANDMARKS[int(cohort_design.order("natural-boundary", row)[:8], 16) % len(LANDMARKS)],
            "stage": "recovery_boundary",
        }
    result = read(Path(row["directory"]) / "result.json")
    if (
        result["instance"] != row["instance"]
        or result["baseline"] != "B0"
        or result["success"] is not False
        or result["reason"] != "tick_budget"
    ):
        raise ValueError("Enriched entry differs from its preregistered B0 failure")
    return cohort_design.choose_boundary({**row, "ticks": result["ticks"]}, "sealed-boundary") or {
        "tick": None,
        "stage": None,
    }


def load_panels(study, frozen):
    folder = study / "final"
    lock = read(folder / "panels.json")
    if lock["freeze_sha256"] != file_sha256(folder / FREEZE) or lock["sealed_sha256"] != frozen["sealed_sha256"]:
        raise ValueError("Panel enrollment belongs to another freeze")
    for f, sha in lock["files_sha256"].items():
        if file_sha256(folder / f) != sha:
            raise ValueError(f"Changed registered panel or boundaries: {f}")
    return {key: read(folder / f"{key}-panel.json")["cases"] for key in PANEL_KEYS}


def prepare(study, frozen):
    folder = study / "final"
    if (folder / "panels.json").exists():
        return load_panels(study, frozen)
    record(
        folder / "opening.json",
        {"freeze_sha256": file_sha256(folder / FREEZE), "sealed_sha256": frozen["sealed_sha256"]},
    )
    # The sole access to the held-out roster, after the frozen model and hash checks.
    raw = (study / "sealed-test.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != frozen["sealed_sha256"]:
        raise ValueError("Sealed roster bytes differ from the preregistration")
    enrolled = json.loads(raw)
    if enrolled["seed"] != cohort_design.SEED:
        raise ValueError("Sealed sample seed differs")
    used = {cohort_design.KNOWN_REGRESSION, *enrolled["excluded_prior_named_instances"]}
    files, capture_jobs = [], []
    for name, field in PANEL_KEYS.items():
        source = enrolled[field]
        if len(source) != 64:
            raise ValueError(f"Expected all 64 preregistered {name} resets")
        panel = []
        for i, row in enumerate(source):
            key, suite, task = row["instance"], row["suite"], row["base_task"]
            if (
                not re.fullmatch(r"libero_(?:10|goal|object|spatial)/[1-9]\d*", key)
                or key.split("/")[0] != suite
                or row["split"] != "test"
                or split_for(suite, task) != "test"
                or enrolled["group_split"].get(suite + "/" + task) != "test"
                or key in used
            ):
                raise ValueError("Invalid or overlapping test instance or original-task split")
            used.add(key)
            boundary = landmark(name, row)
            slug = f"final-{name}-capture-{i // GROUP:02d}"
            capture = folder / "capture" / slug / key
            snapshots = capture / "live-forks"
            tick = boundary["tick"]
            panel.append(
                {
                    **row,
                    "boundary": boundary,
                    "capture_batch": slug,
                    "capture_path": str(capture),
                    "fork_path": str(snapshots / str(tick)) if tick is not None else None,
                    "reset_fork_path": str(snapshots / "0") if name == "natural" else None,
                }
            )
        for off in range(0, len(panel), GROUP):
            sub = panel[off : off + GROUP]
            slug = sub[0]["capture_batch"]
            bounds = {}
            for row in sub:
                items = [{"tick": 0, "stage": "reset"}] if name == "natural" else []
                if row["fork_path"]:
                    items.append(row["boundary"])
                bounds[row["instance"]] = items
            file = f"boundaries/{slug}.json"
            record(folder / file, bounds)
            files.append(file)
            capture_jobs.append(
                {
                    "slug": slug,
                    "args": [
                        "--baseline",
                        "B0",
                        "--setting",
                        "adapted",
                        "--split",
                        "test",
                        "--exact-glass",
                        "--parallel-environments",
                        "4",
                        "--archive-boundaries",
                        str(folder / file),
                        "--instances",
                        *bounds,
                    ],
                    "kind": "eval",
                    "out": str(folder / "capture" / slug),
                }
            )
        file = f"{name}-panel.json"
        record(
            folder / file,
            {
                "panel": name,
                "freeze_sha256": file_sha256(folder / FREEZE),
                "sealed_sha256": frozen["sealed_sha256"],
                "cases": panel,
            },
        )
        files.append(file)
    record(folder / "capture-jobs.json", capture_jobs)
    files.append("capture-jobs.json")
    record(
        folder / "panels.json",
        {**read(folder / "opening.json"), "files_sha256": {f: file_sha256(folder / f) for f in files}},
    )
    return load_panels(study, frozen)


def snapshot_valid(path, row, tick):
    if not path:
        return False
    p = Path(path)
    if not (p / "fork.sha256").is_file() or not (p / "fork.json").is_file():
        return False
    meta = read(p / "fork.json")
    spec = meta["context"]["spec"]
    return (
        fingerprint(meta) == (p / "fork.sha256").read_text()
        and meta["step"] == tick
        and meta["context"]["split"] == "test"
        and spec["original_task"] == row["base_task"]
        and row["instance"] == f"{spec['suite']}/{spec['instance_id']}"
        and meta["context"]["source_policy"]["adapter"] is None
    )


def capture_status(row):
    p, tick = Path(row["capture_path"]), row["boundary"]["tick"]
    status = {
        "instance": row["instance"],
        "boundary": row["boundary"],
        "capture_path": str(p),
        "landmark": "missing",
        "reset_saved": False,
        "prefix_wall_s": None,
        "shared_prefix_success": None,
    }
    if not (p / "result.json").is_file():
        return status
    r = read(p / "result.json")
    if (
        r["instance"] != row["instance"]
        or r["baseline"] != "B0"
        or r["start_tick"] != 0
        or r["success"] != r["official_final_success"]
    ):
        return {**status, "landmark": "invalid_capture"}
    archive = r.get("live_boundary_archive", {})
    status["reset_saved"] = archive.get("0") == "saved" and snapshot_valid(row.get("reset_fork_path"), row, 0)
    if tick is None:
        status["landmark"] = "no_eligible_boundary"
    elif archive.get(str(tick)) == "saved" and snapshot_valid(row["fork_path"], row, tick):
        status.update(landmark="reached", prefix_wall_s=r.get("live_prefix_wall_s", {}).get(str(tick)))
    elif archive.get(str(tick)) == "unreached" and r["ticks"] <= tick:
        success = r["reason"] == "success" and r["success"] is True
        limit = (
            r["reason"] == "tick_budget"
            and r["ticks"] == r["tick_budget"]
            or r["reason"] == "wall_budget"
            and r["elapsed_s"] >= r["wall_budget_s"]
        )
        if (success or limit and r["success"] is False) and math.isfinite(r["wall_s"]):
            status.update(
                landmark="terminal_before_landmark", shared_prefix_success=r["success"], prefix_wall_s=r["wall_s"]
            )
    return status


def lane_parts(name):
    match = re.fullmatch(r"([0-7])([A-Za-z0-9_-]*)", name)
    if not match:
        raise ValueError("Use a GPU index followed by its existing queue suffix")
    return int(match[1]), match[2]


def queue_job(study, job, lane, workers, submit=None):
    """Use the existing lane's atomic .job handoff. A recorded terminal job is never reissued."""
    gpu, suffix = lane_parts(lane)
    slug = job["slug"]
    reg = study / "final/dispatch" / (slug + ".json")
    if reg.exists():
        saved = read(reg)
        if saved["job"] != job:
            raise ValueError(f"Changed registered job: {slug}")
        lane, workers = saved["lane"], saved["workers"]
        gpu, suffix = lane_parts(lane)
    record(reg, {"job": job, "lane": lane, "workers": workers})
    q = study / "services" / ("gpu" + lane) / "queue"
    if not q.is_dir():
        raise ValueError(f"Existing lane queue required: {q}")
    if any((q / (slug + ext)).exists() for ext in (".job", ".active", ".done", ".failed")):
        return False
    if job["kind"] == "eval":
        payload = {k: job[k] for k in ("kind", "out", "args")}
    else:
        # enqueue.submit stores each fork and its exact command as the canonical result index.
        cases = [({"instance": r["instance"]}, Path(r["fork"])) for r in job["cases"]]
        index = study / "queues" / (slug + ".json")
        if not index.exists():
            submit(gpu, slug, cases, job["args"], workers=workers, lane_suffix=suffix)
            return True
        expected = [
            {"name": r["instance"].replace("/", "-") + "-" + p.name, "fork": str(p), "args": job["args"]}
            for r, p in cases
        ]
        if read(index) != expected:
            raise ValueError(f"Conflicting fork queue index: {slug}")
        payload = {
            "kind": "lite_batch",
            "out": str(study / "forks" / slug),
            "args": ["--cases", str(index), "--workers", str(workers)],
        }
    if Path(payload["out"]).exists():
        raise FileExistsError(f"Output exists without its queued job: {slug}")
    record(q / (slug + ".job"), payload)
    return True


def enqueue_module(study):
    mod = local_module("frozen_lite_enqueue", study / "enqueue.py")
    if mod.STUDY.resolve() != study:
        raise ValueError("Queue module belongs to a different study")
    return mod


def fork_jobs(study, frozen, panels):
    b = frozen["budget"]
    argv = [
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
    checkpoint = frozen["student"]["checkpoint"]
    for name, panel in panels.items():
        for off in range(0, len(panel), GROUP):
            rows = panel[off : off + GROUP]
            # Submit a fixed group when capture is complete, or its worker recorded a failure.
            capture = Path(rows[0]["capture_path"]).parents[1]
            reg = study / "final/dispatch" / (rows[0]["capture_batch"] + ".json")
            failed = False
            if reg.exists():
                lane = read(reg)["lane"]
                failed = (
                    study / "services" / ("gpu" + lane) / "queue" / (rows[0]["capture_batch"] + ".failed")
                ).exists()
            if not (capture / "summary.json").is_file() and not failed:
                continue
            statuses = [(r, capture_status(r)) for r in rows]
            reached = [
                {"instance": r["instance"], "fork": r["fork_path"]}
                for r, s in statuses
                if s["landmark"] == "reached"
            ]
            resets = [
                {"instance": r["instance"], "fork": r["reset_fork_path"]} for r, s in statuses if s["reset_saved"]
            ]
            configs = [
                ("controls", "native", reached, ["--arms", "A0", "A1", "A2", "A3"]),
                ("forced", "student", reached, ["--arms", "A4", "--lite-checkpoint", checkpoint]),
            ]
            if name == "natural":
                configs += [
                    ("reset-native", "native", resets, ["--arms", "A0"]),
                    ("reset-default", "student", resets, ["--arms", "A0", "--act-checkpoint", checkpoint]),
                ]
            for label, role, cases, args in configs:
                if cases:
                    yield role, off // GROUP, {
                        "slug": f"final-{name}-{label}-{off//GROUP:02d}",
                        "kind": "lite_batch",
                        "args": [*args, *argv],
                        "cases": cases,
                    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("freeze", "prepare", "submit-captures", "submit-forks", "status"))
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--selection-evidence", type=Path, nargs="+")
    p.add_argument("--g2", choices=("passed", "unmet"))
    p.add_argument("--router", choices=("default-act",))
    p.add_argument("--teacher", choices=("short",))
    p.add_argument("--perception-mode", choices=("primary", "crossview"), default="primary")
    p.add_argument("--option-steps", type=int, choices=(32, 64, 128))
    p.add_argument("--program-calls", type=int, default=8)
    p.add_argument("--suffix-steps", type=int, default=8)
    p.add_argument("--native-lanes", nargs="+")
    p.add_argument("--student-lanes", nargs="+")
    p.add_argument("--workers", type=int, choices=range(1, 7), default=4)
    p.add_argument("--out", type=Path, help="Save a new capture status file")
    args = p.parse_args(argv)
    study = args.study.resolve(strict=True)
    folder = study / "final"
    if args.stage == "freeze":
        if not all(
            (args.checkpoint, args.selection_evidence, args.g2, args.router, args.teacher, args.option_steps)
        ):
            p.error(
                "freeze requires --checkpoint, --selection-evidence, --g2, --router, --teacher and --option-steps"
            )
        obj = contract(
            study,
            args.checkpoint,
            args.selection_evidence,
            args.g2 == "passed",
            args.option_steps,
            args.program_calls,
            args.suffix_steps,
            args.perception_mode,
        )
        record(folder / FREEZE, obj)
        print("freeze", file_sha256(folder / FREEZE))
        return
    if not (folder / FREEZE).is_file():
        raise FileNotFoundError("No explicit model freeze. Sealed panels have not been loaded.")
    with (folder / ".planner.lock").open("a+") as local_lock:
        fcntl.flock(local_lock, fcntl.LOCK_EX)
        locked = check_freeze(study)
        if args.stage == "prepare":
            panels = prepare(study, locked)
            print(json.dumps({k: len(v) for k, v in panels.items()}))
            return
        panels = load_panels(study, locked)
        if args.stage == "status":
            status = {name: [capture_status(row) for row in rows] for name, rows in panels.items()}
            if args.out is not None:
                record(args.out, status)
            from collections import Counter

            print(json.dumps({name: dict(Counter(r["landmark"] for r in rows)) for name, rows in status.items()}))
            return
        if not args.native_lanes or (args.stage == "submit-forks" and not args.student_lanes):
            p.error("submission requires --native-lanes, and for forks also --student-lanes")
        for lane in [*args.native_lanes, *(args.student_lanes or [])]:
            lane_parts(lane)
        if set(args.native_lanes).intersection(args.student_lanes or []):
            p.error("Native and frozen student RPC identities require distinct queues")
        if args.stage == "submit-captures":
            jobs = read(folder / "capture-jobs.json")
            count = sum(
                queue_job(study, j, args.native_lanes[i % len(args.native_lanes)], args.workers)
                for i, j in enumerate(jobs)
            )
        else:
            submit = enqueue_module(study).submit
            count = 0
            for role, i, j in fork_jobs(study, locked, panels):
                lanes = args.native_lanes if role == "native" else args.student_lanes
                count += queue_job(study, j, lanes[i % len(lanes)], args.workers, submit)
        print("newly submitted", count)


if __name__ == "__main__":
    main()
