"""Evaluate the physical rescue gate and atomically submit one authorized train-only online router job."""

from __future__ import annotations
from rua_dualmode.paths import RUA_ROOT

import argparse
import fcntl
import json
import os
from pathlib import Path
import re

from rua_dualmode.libero.benchmark.libero_plus.config import require_permit
from rua_dualmode.libero.evaluation.causal_physical_recovery import analyze, design, lock_contract, read, require, save
from rua_dualmode.libero.evaluation.weights import file_sha256


def decision(audit):
    positives = audit["positives"]
    groups = set(s["original"] for s in positives)
    splits = {s["split"] for s in positives}
    require(groups == set(audit["positive_originals"]), "Positive state/group census mismatch")
    paired = audit["paired_states"]
    require(
        len({r["state_hash"] for r in paired}) == len(paired)
        and all(
            r["split"] in {"train", "dev"} and r["student_sha256"] == audit["frozen"]["adapter_sha256"]
            for r in paired
        ),
        "Duplicate state, wrong partition or mixed student in router inputs",
    )
    named = {r["state_hash"]: (r["original"], r["split"]) for r in paired}
    require(
        all(
            named.get(r["state_hash"]) == (r["original"], r["split"])
            for r in positives + audit["negative_states"]
        ),
        "Trigger evidence is absent from strict pairs",
    )
    require(
        all(
            p["split"] != "dev" or p["original"] not in audit["frozen"]["train_originals"] for p in positives
        ),
        "Development group contributed to student gradients",
    )
    require(
        all(p["state_hash"] not in audit["frozen"]["train_states"] for p in positives),
        "A fitted SFT fork cannot supply new positive evidence",
    )
    checks = {
        "three_independent_original_tasks": len(groups) >= 3,
        "positive_training_and_heldout_development": splits == {"train", "dev"},
        "observed_harmful_intervention": bool(audit["negative_states"]),
        "frozen_checkpoint_and_harness": bool(
            audit["frozen"]["harness"]["harness"] and audit["frozen"]["adapter_sha256"]
        ),
        "locked_train_dev_split": bool(audit["frozen"]["split_sha256"]),
    }
    return dict(
        triggered=all(checks.values()),
        checks=checks,
        frozen=audit["frozen"],
        positive_originals=sorted(groups),
        positives=positives,
        negative_states=audit["negative_states"],
        paired_states=paired,
        pretest_originals={
            "train": sorted({r["original"] for r in paired if r["split"] == "train"}),
            "dev": sorted({r["original"] for r in paired if r["split"] == "dev"}),
        },
    )


def terminal_claim(study, order):
    # Physical jobs use the original leased queue terminal record. Code jobs are
    # consumed by the supervisor already serving that exact Code checkpoint.
    slug = order["slug"]
    if order.get("family") == "code":
        status = study/"router"/"terminals"/(slug+".json")
        terminal = read(status) if status.is_file() else {}
        return terminal.get("status") in {"complete","failed"} and terminal.get("trigger_sha256")==order["trigger_sha256"]
    queue = study/"services"/order["lane"]/"queue"
    return any(p.is_file() and read(p) == order["job"] for p in
               (queue/(slug+".done"), queue/(slug+".failed")))


def reserve_claim(study, order):
    """Under the shared dispatch lock, allow a new candidate only after a terminal predecessor."""
    folder = study/"router"
    claim = folder/"dispatch.json"
    save(folder/"candidates"/(order["slug"]+".json"),order)
    if claim.exists():
        active = read(claim)
        if active == order:
            return True
        if not terminal_claim(study,active):
            return False
        if terminal_claim(study,order):
            return False
        save(folder/"history"/(active["slug"]+".json"),active)
        save(claim,order,immutable=False)
    else:
        save(claim,order)
    return True


def publish(study, receipt, gate, lane, permit, batch_checkpoint=False):
    if not gate["triggered"]:
        return None
    require(re.fullmatch(r"gpu[0-7](?:-[A-Za-z0-9_-]+)?", lane), "Invalid existing lane name")
    for scope in ("fork", "fit", "policy"):
        require_permit(permit, scope)
    folder = study / "services" / lane
    ready = read(folder / "ready.json")
    if batch_checkpoint:
        from rua_dualmode.libero.evaluation.serve_lite import lite_identity
        require(ready["role"] in {"lite", "native"}
                and lite_identity(gate["frozen"]["checkpoint"])["adapter_sha256"] == gate["frozen"]["adapter_sha256"],
                "Unable to serve the frozen student in the leased router job")
    else:
        require(
            ready["role"] == "lite"
            and ready["hello"]["identity"]["adapter_sha256"] == gate["frozen"]["adapter_sha256"]
            and Path(ready["hello"]["identity"]["adapter"]).resolve() == Path(gate["frozen"]["checkpoint"]),
            "Live policy lease serves a different student",
        )
    for pid in (ready["supervisor"], ready["pid"]):
        os.kill(pid, 0)
    claim = study / "router" / "dispatch.json"
    claim.parent.mkdir(parents=True, exist_ok=True)
    token = "router-" + gate["frozen"]["adapter_sha256"][:12]
    job = {
        "kind": "router",
        "out": str(study / "router" / token),
        "args": ["--trigger", str(receipt.resolve())],
    }
    if batch_checkpoint:
        job["args"].append("--serve-frozen-in-job")
    with (claim.parent / ".dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        order = {"lane": lane, "slug": token, "job": job, "trigger_sha256": file_sha256(receipt)}
        if not reserve_claim(study, order):
            return {"registered": order, "shared_dispatch": read(claim)}
        queue = folder / "queue"
        existing = [
            queue / (token + suffix)
            for suffix in (".done", ".failed", ".active", ".job")
            if (queue / (token + suffix)).exists()
        ]
        if not existing:
            require(
                not Path(job["out"]).exists(),
                "Run exists without queue terminal record; keep original diagnostics",
            )
            save(queue / (token + ".job"), job)
        elif not all(read(p) == job for p in existing):
            raise ValueError("Found another job with the same study dispatch key")
    return order


def validate_for_online(receipt):
    gate = read(receipt)
    study = Path(gate["study"])
    require(
        gate["triggered"]
        and gate["preregistration_sha256"] == file_sha256(study / "design/preregistered.json")
        and gate["audit_sha256"] == file_sha256(Path(gate["audit_file"])),
        "Missing immutable physical gate audit",
    )
    a = read(Path(gate["audit_file"]))
    d = decision(a)
    require(
        all(gate[k] == d[k] for k in d)
        and gate["frozen"]["split_sha256"] == file_sha256(study / "design/study-cohort.json")
        and a["frozen"]["cheap_sha256"] == file_sha256(Path(a["cheap_file"])),
        "Published gate or partition changed",
    )
    require(
        all(file_sha256(Path(f)) == h for f, h in gate["frozen"].get("gate_cohorts_sha256", {}).items()),
        "Registered gate state groups changed",
    )
    from rua_dualmode.libero.evaluation.lite_pairs import audit_arm

    verified = set()
    for state in a["states"]:
        if not (state["positive"] or state["negative"]):
            continue
        rows = [
            state["primary"],
            *state["controls"].values(),
            *state["matched_duration"],
            *state["student_repeats"],
        ]
        for extra in state.get("extra_geometry", {}).values():
            rows.extend(extra)
        for rec in rows:
            if rec["file"] in verified:
                continue
            f = Path(rec["file"])
            require(
                file_sha256(f) == rec["sha256"],
                "A real qualifying fork result changed after gate verification",
            )
            branch = audit_arm(f)
            require(branch["state_hash"] == state["primary"]["state_hash"], "Frozen qualifying start changed")
            for interval in rec["physical"].get("intervals", []):
                if not interval.get("reviewed_levels"):
                    continue
                require(
                    file_sha256(Path(interval["path"])) == interval["source_file_sha256"],
                    "Frozen physical evidence changed",
                )
                for refs in interval.get("semantic_reviews", []):
                    require(
                        file_sha256(Path(refs["verdict"])) == refs["verdict_sha256"]
                        and file_sha256(Path(refs["annotation"])) == refs["annotation_sha256"],
                        "Qualifying public semantic review changed",
                    )
            verified.add(rec["file"])
    root = RUA_ROOT
    h, t = lock_contract(root, gate["frozen"]["perception_mode"])
    require(
        h == gate["frozen"]["harness"] and t == gate["frozen"]["teacher_sources"],
        "Frozen executable physical contract changed",
    )
    return gate


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--cheap", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lane", required=True, help="Ready, existing leased lane")
    p.add_argument("--serve-frozen-in-job", action="store_true", help="Load the audited adapter inside the finite router job")
    p.add_argument("--permit", type=Path, required=True)
    args = p.parse_args(argv)
    study = args.study.resolve()
    out = args.out.resolve()
    design(study)
    require(out.is_relative_to(study), "Trigger output must live in this physical study")
    evidence = out.with_name(out.stem + "-audit.json")
    if out.exists():
        gate = read(out)
        require(
            gate["study"] == str(study)
            and gate["frozen"]["checkpoint"] == str(args.checkpoint.resolve())
            and gate["frozen"]["cheap_sha256"] == file_sha256(args.cheap)
            and gate["audit_sha256"] == file_sha256(evidence),
            "This gate receipt already belongs to a different audit",
        )
    else:
        audit = analyze(study, args.checkpoint, args.cheap, evidence)
        gate = {
            **decision(audit),
            "study": str(study),
            "preregistration_sha256": audit["preregistration_sha256"],
            "audit_file": str(evidence),
            "audit_sha256": file_sha256(evidence),
        }
        save(out, gate)
    launched = publish(study, out, gate, args.lane, args.permit, args.serve_frozen_in_job)
    print(json.dumps({"triggered": gate["triggered"], "checks": gate["checks"], "dispatch": launched}))


if __name__ == "__main__":
    main()
