"""Freeze a deployable cheap policy and audit new physical students on enrolled paired train/dev states."""

from __future__ import annotations
from rua_dualmode.paths import RUA_ROOT

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np

from rua_dualmode.libero.agent_harness.physical_pixel_wire import PHYSICAL_VARIANTS, PIXEL_VARIANTS, contract_digest
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, policy_identity
from rua_dualmode.libero.evaluation.lite_effects import flag, paired_effect, video_check
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery.physical_admissions import calibrated_views, reviews, inspect_intervals, semantic_binding, task_relevance
from rua_dualmode.libero.recovery.physical_evidence import sensor_frames, load_record
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.physical_policy import costed_return


CHEAP = ("A0", "A1", "A2", "physical_t1", "physical_t3", "physical_t3_feedback")
MATCH = ("state_hash", "first_proposal_sha256", "design_sha256", "tick_budget", "wall_budget_s")
TEACHERS = CHEAP[3:]
FIXED_ACTIONS = frozenset(("open_only", "open_hold", "delta_only", "fixed_sequence"))
MODE_FILES = {
    "physical": (
        "agent_harness/physical_control.py",
        "agent_harness/physical_progress.py",
        "recovery/object_progress.py",
    ),
    "physical_payload": (
        "agent_harness/physical_control.py",
        "agent_harness/physical_progress.py",
        "agent_harness/physical_payload.py",
        "recovery/object_progress.py",
    ),
    "physical_release": (
        "agent_harness/physical_control.py",
        "agent_harness/physical_progress.py",
        "agent_harness/physical_payload.py",
        "agent_harness/physical_release.py",
        "recovery/object_progress.py",
    ),
}
TEACHER_FILES = {
    "physical_t1": ("agent_harness/physical_teacher.py",),
    "physical_t3": ("agent_harness/physical_teacher.py",),
    "physical_t3_feedback": (
        "agent_harness/physical_teacher.py",
        "agent_harness/physical_teacher_feedback.py",
    ),
}
MODE_FILES["physical_prefix"] = (
    *MODE_FILES["physical_release"],
    "agent_harness/physical_native_prefix.py",
    "agent_harness/physical_teacher.py",
    "agent_harness/physical_teacher_reground.py",
)
MODE_FILES["physical_pixels"] = (
    *MODE_FILES["physical_release"],
    "agent_harness/physical_pixels.py",
    "agent_harness/physical_bundle.py",
)
MODE_FILES["physical_prefix_patch"] = (*MODE_FILES["physical_prefix"], "recovery/prefix_tracks.py")
MODE_FILES["physical_fusion"] = tuple(
    dict.fromkeys(
        (
            *MODE_FILES["physical_pixels"],
            *MODE_FILES["physical_prefix_patch"],
            "agent_harness/physical_teacher_feedback.py",
        )
    )
)
EXTRA_VETO = ("physical_t3_reground",)
FUSION_VETO = ("physical_t3_reground", "physical_t3_prefix", "physical_t3_pixels")
TEACHER_FILES["physical_t3_reground"] = (
    *TEACHER_FILES["physical_t3_feedback"],
    "agent_harness/physical_teacher_reground.py",
)
TEACHER_FILES["physical_t3_prefix"] = (
    *TEACHER_FILES["physical_t3_reground"],
    "agent_harness/physical_prefix_teacher.py",
)
TEACHER_FILES["physical_t3_pixels"] = (
    *TEACHER_FILES["physical_t3_reground"],
    "agent_harness/physical_teacher_pixels.py",
)
LITE_COMMON = ("agent_harness/lite_wire.py", "agent_harness/lite_recovery.py", "agent_harness/libero_plus.py")


def read(p):
    return json.loads(p.read_text())


def lines(p):
    with p.open() as stream:
        return list(map(json.loads, stream))


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


def save(path, data, *, immutable=True, newline=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            if newline:
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            if immutable:
                try:
                    os.link(tmp, path)
                except FileExistsError:
                    require(read(path) == data, f"Immutable receipt already exists and differs: {path}")
            else:
                os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def declare_support(study, out):
    root = study / "design"
    panel, cohort = root / "development-panel.json", root / "study-cohort.json"
    groups = {}
    for r in read(panel)["cases"]:
        if r["split"] != "train":
            continue
        orig = r["suite"] + "/" + r["base_task"]
        require(orig not in groups, "Duplicate training original")
        alt = [
            [v["instance"], v["boundaries"][0]["tick"]]
            for v in read(cohort)["selected"]
            if v["split"] == "train"
            and v["suite"] + "/" + v["base_task"] == orig
            and v["instance"] != r["instance"]
            and v["boundaries"]
        ]
        alt.sort(
            key=lambda x: hashlib.sha256(("physical-v2-cheap-support-v1|" + repr(x)).encode()).hexdigest()
        )
        groups[orig] = {"primary": [r["instance"], r["boundary"]["tick"]], "alternates": alt}
    outval = dict(
        preregistration_sha256=file_sha256(root / "preregistered.json"),
        panel_sha256=file_sha256(panel),
        cohort_sha256=file_sha256(cohort),
        split="train",
        unit="one independent physical fork per original task",
        strategy=list(CHEAP),
        selection="highest official success count on shared train states; then lowest sum of control-loop wall seconds; then list order",
        support="Use primary for each original if all frozen policies have valid matching results. Advance to next registered alternate only after the unavailable primary has terminal invalid restore or missing/unreached capture; never after an unattempted queued primary or because of outcomes. Keep missing originals in the denominator.",
        groups=groups,
    )
    save(out, outval, newline=False)
    return outval


def design(study):
    d = read(study / "design/preregistered.json")
    b = d["budget"]
    require(
        d["trigger"]["tasks"] == 3
        and b["option_steps"] == 128
        and b["program_calls"] == 16
        and b["suffix_steps"] == 16
        and b["A2_stride"] == 2
        and d["router_reward"]["wall_normalizer_s"] == 600,
        "Unknown physical study design",
    )
    return d


def sampled(study, sources):
    cases = {}
    for rel in sources:
        require(
            Path(rel).name
            in {
                "development-panel.json",
                "study-cohort.json",
                "pre-release-cohort.json",
                "cheap-training-support.json",
            }
            or not any(x in str(rel).lower() for x in ("sealed", "test")),
            "Cannot use a sealed test roster for a training gate",
        )
        src = read(rel)
        for row in src.get("cases", src.get("selected", [])):
            require(
                row["split"] in ("train", "dev")
                and split_for(row["suite"], row["base_task"]) == row["split"],
                "Non-training/development task in gate data",
            )
            for mark in row.get("boundaries", [row.get("boundary")]):
                if mark is None:
                    continue
                k = (row["instance"], mark["tick"])
                old = cases.setdefault(k, {**row, "boundary": mark})
                require(
                    (old["suite"], old["base_task"], old["split"], old["boundary"]["stage"])
                    == (row["suite"], row["base_task"], row["split"], mark["stage"]),
                    "Conflicting enrolled boundary",
                )
    return cases


def pin_captures(study, cases):
    for k, r in cases.items():
        candidates = sorted(
            (study / "capture").glob(f"020-contact-capture-*/{k[0]}/live-forks/{k[1]}/fork.sha256")
        )
        if candidates:
            if len({f.read_text() for f in candidates}) != 1:
                raise ValueError("Multiple distinct primary captures of one enrolled boundary")
            r["fork_path"] = str(candidates[0].parent.resolve())


def key(row):
    return tuple(row[k] for k in MATCH)


def files_contract(folder, inv, mode, role):
    provided = {**inv.get("source_sha256", {}), **inv.get("physical_sources", {})}
    expected = (*LITE_COMMON, *MODE_FILES[mode], *TEACHER_FILES.get(role, ()))
    require(
        all(re.fullmatch(r"[0-9a-f]{64}", provided.get(path, "")) for path in expected),
        f"Missing behavior-source digest in {folder}",
    )
    harness = {p: provided[p] for p in (*LITE_COMMON, *MODE_FILES[mode])}
    teacher = {p: provided[p] for p in TEACHER_FILES.get(role, ())}
    return {"harness": harness, "perception_mode": mode}, teacher


def verify_fixed_commands(folder, row, variant):
    from rua_dualmode.libero.agent_harness import jaw_reset_control as jaw_reset_control

    component = Path(jaw_reset_control.__file__).resolve()
    require(
        variant in FIXED_ACTIONS
        and row["teacher"]["module"] == jaw_reset_control.__name__
        and row["teacher"]["sha256"] == file_sha256(component),
        "Unrecognized fixed command comparator",
    )
    require(
        not any(c["mode"] in ("LITE", "AGENT") for c in row["policy_calls"]),
        "A fixed control used model decisions",
    )
    expected = jaw_reset_control.comparator(variant)
    dec = lines(folder / "lite_decisions.jsonl")
    events = lines(folder / "option_events.jsonl")
    require(len(dec) == len(events), "Fixed option lost a program receipt")
    for x, ev in zip(dec, events):
        require(
            expected(SimpleNamespace(instruction=x["instruction"]), x["executed_actions"], x["turns"])
            == ev["program"],
            "Actual fixed control differs from the prescribed action sequence",
        )
    return {"agent_harness/jaw_reset_control.py": file_sha256(component)}


def proof_index(study):
    return reviews(study / "evidence" / "semantic")


def local_effect(folder, events, review_map, instruction):
    """Verify the intervention's public evidence. Blank/ambiguous receipts never imply object progress."""
    a = {"path": str(folder), "public_instruction": instruction}
    # The same numeric record can be reproduced on different runs or found at multiple
    # list positions. Review by the exact files actually viewed by the annotator.
    inspect_intervals(a, events, {})
    levels = set()
    hypotheses = set()
    for interval in a["intervals"]:
        identity = interval["sha256"]
        f = Path(interval["path"])
        idx = interval["source_index"]
        proof, _ = load_record(f, idx)
        frames, ends = sensor_frames(folder, proof, f, idx)
        binding = (
            {"source_file_sha256": file_sha256(f), "source_index": idx, "endpoint_files": ends}
            if idx is not None
            else {}
        )
        matched_notes = []
        other_notes = []
        for verdict, annotation in review_map.get(identity, []):
            note = read(annotation)
            v = read(verdict)
            hashes_match = all(note.get(k) == value and v.get(k) == value for k, value in binding.items())
            if hashes_match:
                hashes_match = all(
                    check["sha256"]
                    == file_sha256(folder / frames[check["phase"]]["cameras"][check["camera"]]["rgb"])
                    for check in note["checks"] + note.get("goal_checks", [])
                )
            if hashes_match:
                matched_notes.append((verdict, annotation))
            else:
                other_notes.append(str(verdict))
        labels, status, refs = semantic_binding(
            folder, proof, identity, matched_notes, frames=frames, binding=binding
        )
        if interval["task_relevance_basis"] != "verification_names_a_different_object":
            role, basis = task_relevance(proof, instruction, matched_notes)
            interval.update(task_relevance=role, task_relevance_basis=basis)
        if interval["task_relevance"] not in ("intended_target", "justified_subtask"):
            labels = []
        interval.update(
            reviewed_levels=labels,
            semantic_status=status,
            semantic_reviews=refs,
            other_frame_reviews=other_notes,
        )
        # A resolved change toward a task relevant named surface supports L1 even when no
        # object moved. Use the exact before/after sensor paths used by the blinded annotator.
        refs = interval["semantic_reviews"]
        if (
            interval["task_relevance"] in ("intended_target", "justified_subtask")
            and refs
            and all(r["target_four_frames"] for r in refs)
        ):
            radii = []
            unc = []
            hands = []
            for phase in ("before", "after"):
                frame = frames[phase]
                obs = frame["selections"].get(proof["target"], {}).get("agentview", {}).get("public", {})
                point, sd = obs.get("center_m"), obs.get("center_uncertainty_m")
                if point is None or sd is None:
                    break
                coords = np.asarray(point, dtype=float)
                sigma = np.asarray(sd, dtype=float)
                if (
                    coords.shape != (3,)
                    or sigma.shape not in ((), (3,))
                    or not np.isfinite(coords).all()
                    or not np.isfinite(sigma).all()
                    or (sigma < 0).any()
                ):
                    break
                hand = np.asarray(frame["robot"]["eef_position_m"])
                hands.append(hand)
                radii.append(float(np.linalg.norm(np.asarray(point) - hand)))
                unc.append(float(np.linalg.norm(sigma)))
            if (
                len(radii) == 2
                and radii[0] - radii[1] > max(sum(unc), 0.005)
                and np.linalg.norm(hands[1] - hands[0]) > 0.005
            ):
                labels = sorted(set(labels) | {"L1"})
                interval["reviewed_levels"] = labels
        levels.update(labels)
        hypotheses.update(
            l for l, status in interval["original_levels"].items() if status["status"] == "supported"
        )
    return {
        "reviewed_levels": sorted(levels),
        "provisional_levels": sorted(hypotheses),
        "intervals": a["intervals"],
    }


def freeze_student(path, mode):
    ck = Path(path).resolve(strict=True)
    meta = read(ck / "lite.json")
    cfg = read(ck.parent / "config.json")
    require(
        meta["variant"] in PHYSICAL_VARIANTS
        and cfg["variant"] == meta["variant"]
        and meta["base_sha256"] == policy_identity("native")["base_sha256"]
        and meta["contract_sha256"] == contract_digest(meta["variant"]),
        "Student is not a frozen S6–S8",
    )
    if mode == "physical_fusion":
        require(
            meta["variant"] in PIXEL_VARIANTS and not any("diagnostic" in z.lower() for z in ck.parts),
            "Only frozen physical PX release checkpoints qualify on the final fusion interface",
        )
    journal = lines(ck.parent / "fit.jsonl")
    require(
        meta["step"] == cfg["steps"] and [r["step"] for r in journal] == list(range(1, meta["step"] + 1)),
        "Incomplete SFT optimizer history",
    )
    parent_dir = Path(cfg["init_checkpoint"])
    parent = read(parent_dir / "lite.json")
    require(
        file_sha256(parent_dir / "adapter_model.safetensors") == parent["adapter_sha256"],
        "Frozen S5 parent weights changed",
    )

    require(
        parent["variant"] == "S5" and parent["base_sha256"] == meta["base_sha256"], "Student must start at S5"
    )
    for f, k in (
        ("adapter_model.safetensors", "adapter_sha256"),
        ("adapter_config.json", "adapter_config_sha256"),
    ):
        require(file_sha256(ck / f) == meta[k], "Changed frozen checkpoint bytes")
    observed = read(ck.parent / "retention.json")
    require(len(observed) == 2 * meta["retention_inputs"] > 0, "Missing retention comparisons")
    with np.load(ck.parent / "fixed-actions.npz", allow_pickle=False) as arrays:
        for i, r in enumerate(observed):
            prefix = f"{i//2}_{r['output']}_"
            a, b = arrays[prefix + "before"], arrays[prefix + "disabled"]
            require(
                r["shape"] == list(a.shape) == list(b.shape) == [8, 7]
                and r["max_abs_diff"] == 0.0
                and r["equal"]
                and np.array_equal(a, b),
                "Native ACT retention changed",
            )
    data = Path(cfg["data"])
    split_states, split_groups = {}, {}
    for part in ("train", "dev"):
        f = data / (part + ".jsonl")
        require(file_sha256(f) == cfg["source_sha256"][f.name], "Changed supervision source")
        rows = lines(f)
        groups = {f"{r['suite']}/{r['original_task']}" for r in rows}
        require(
            len(rows) == cfg[part + "_rows"]
            and all(r["split"] == part == split_for(r["suite"], r["original_task"]) for r in rows),
            "SFT split mismatch",
        )
        split_states[part] = sorted({r["state_id"] for r in rows})
        split_groups[part] = sorted(groups)
    require(not set(split_groups["train"]) & set(split_groups["dev"]), "SFT split overlaps")
    return dict(
        checkpoint=str(ck),
        variant=meta["variant"],
        adapter_sha256=meta["adapter_sha256"],
        adapter_config_sha256=meta["adapter_config_sha256"],
        contract_sha256=meta["contract_sha256"],
        parent_s5_sha256=parent["adapter_sha256"],
        sft_steps=meta["step"],
        optimizer=cfg["optimizer"],
        rank=cfg["rank"],
        learning_rate=cfg["lr"],
        base_sha256=meta["base_sha256"],
        perception_mode=mode,
        fit_sha256=file_sha256(ck.parent / "fit.jsonl"),
        data_sha256=cfg["source_sha256"],
        train_originals=split_groups["train"],
        train_states=split_states["train"],
        dev_states=split_states["dev"],
        retention_sha256=file_sha256(ck.parent / "fixed-actions.npz"),
    )


def label(arm, args, checkpoint):
    if arm == "A3":
        return flag(args, "--teacher")
    if (
        arm == "A4"
        and checkpoint
        and "--lite-checkpoint" in args
        and Path(flag(args, "--lite-checkpoint")).resolve() != Path(checkpoint)
    ):
        return "S5" if Path(flag(args, "--lite-checkpoint")).resolve().parent.name == "S5-expanded" else None
    if arm == "A4":
        return (
            "candidate"
            if checkpoint and Path(flag(args, "--lite-checkpoint")).resolve() == Path(checkpoint)
            else None
        )
    if arm == "A1" and "--hold-steps" in args:
        return "duration_hold"
    if arm == "A2" and "--replan-duration" in args:
        return "duration_replan"
    if arm == "A0" and "--act-checkpoint" in args:
        return None
    return arm


def inventory(study, cases, mode, *, frozen=None, cheap_only=False, review_map=None):
    """Read only enrolled train/dev outputs. Attempts are ordered by immutable batch registration."""
    by_name = {a.replace("/", "-") + "-" + str(t): (a, t) for a, t in cases}
    bucket = defaultdict(lambda: defaultdict(list))
    errors = []
    seen = set()
    pending = []
    b = design(study)["budget"]
    review_map = review_map or {}
    for q in sorted((study / "queues").glob("*.json"), key=lambda f: (f.stat().st_mtime_ns, f.name)):
        if q.stem.lower().startswith(("sealed", "final-", "test-", "heldout-")):
            continue
        for item in read(q):
            name = item["name"]
            if name not in by_name:
                continue
            k = by_name[name]
            args = item["args"]
            fork = Path(item["fork"]).resolve()
            if not fork.is_relative_to((study / "capture").resolve()):
                continue
            if cases[k].get("fork_path") and fork != Path(cases[k]["fork_path"]):
                continue
            i = args.index("--arms") + 1
            while i < len(args) and not args[i].startswith("--"):
                arm = args[i]
                i += 1
                tag = label(arm, args, frozen["checkpoint"] if frozen else None)
                if not cheap_only and arm == "A3" and flag(args, "--perception-mode") != mode:
                    continue
                veto = (
                    ("veto:" + tag)
                    if not cheap_only
                    and arm == "A3"
                    and isinstance(tag, str)
                    and (tag.startswith("physical_") or tag in FIXED_ACTIONS)
                    and tag not in TEACHERS
                    else None
                )
                if (
                    not veto
                    and tag not in (*CHEAP, "duration_hold", "duration_replan", "candidate", "S5", "A5", "TA")
                    or (cheap_only and tag not in CHEAP)
                ):
                    continue
                if (veto or tag in (*TEACHERS, "candidate", "S5", "TA")) and flag(
                    args, "--perception-mode"
                ) != mode:
                    continue
                folder = study / "forks" / q.stem / name / arm
                f = folder / "result.json"
                reg = dict(instance=k[0], tick=k[1], role=tag, batch=q.stem, path=str(folder), fork=str(fork))
                if not f.exists():
                    st = folder / "interrupted.json"
                    if st.is_file():
                        errors.append({**reg, "error": read(st)["error"]})
                    else:
                        pending.append(reg)
                    continue
                try:
                    r = audit_arm(f)
                    video_check(folder / "episode.mp4", r["ticks"] + 1)
                    inv = read(folder.parent / "invocation.json")
                    d = read(folder / "design.json")
                    require(
                        r["instance"] == k[0]
                        and r["tick"] == k[1]
                        and r["arm"] == arm
                        and (r["suite"], r["original_task"], r["split"])
                        == (cases[k]["suite"], cases[k]["base_task"], cases[k]["split"])
                        and Path(r["fork"]).resolve() == fork == Path(inv["fork"]).resolve()
                        and r["stage"] == cases[k]["boundary"]["stage"],
                        "Wrong episode, start, stage or split",
                    )
                    require(
                        (d["option_steps"], d["program_calls"], d["suffix_steps"], d["replan_steps"])
                        == (b["option_steps"], b["program_calls"], b["suffix_steps"], b["A2_stride"]),
                        "Different registered budget",
                    )
                    rid = r["first_proposal_request"]["id"]
                    require(rid not in seen, "Reused model request as a repeated physical trajectory")
                    h = teacher = None
                    effects = {"reviewed_levels": [], "provisional_levels": [], "intervals": []}
                    prog = {}
                    if veto or tag in (*TEACHERS, "candidate", "S5", "TA"):
                        require(inv["perception_mode"] == mode, "Different physical interface")
                        h, teacher = files_contract(folder, inv, mode, tag)
                        if tag in TEACHERS or veto:
                            t = r["teacher"]
                            require(
                                t["variant"] == tag
                                and t["kind"]
                                == ("fixed_jaw_control" if tag in FIXED_ACTIONS else "verified_geometry")
                                and (
                                    t["sha256"] == teacher[TEACHER_FILES[tag][-1]]
                                    if tag in TEACHER_FILES
                                    else bool(t["sha256"])
                                ),
                                "Teacher recipe version mismatch",
                            )
                        if tag in FIXED_ACTIONS:
                            teacher = verify_fixed_commands(folder, r, tag)
                        if tag == "S5":
                            require(
                                r["policy"].get("adapter_variant") == "S5"
                                and r["policy"].get("adapter_sha256") == frozen["parent_s5_sha256"],
                                "Wrong S5 baseline release",
                            )
                        if tag == "candidate":
                            require(
                                r["policy"].get("adapter_variant") == frozen["variant"]
                                and r["policy"]["adapter_sha256"] == frozen["adapter_sha256"]
                                and r["policy"].get("adapter_contract_sha256") == frozen["contract_sha256"],
                                "Student version mismatch",
                            )
                        # True/public decisions and executed program alignment were checked by audit_arm.
                        ev = lines(folder / "option_events.jsonl")
                        if not cheap_only:
                            try:
                                calibrated_views(
                                    folder, lines(folder / "lite_decisions.jsonl") if ev else [], ev
                                )
                                effects = local_effect(
                                    folder,
                                    ev,
                                    review_map,
                                    read(fork / "fork.json")["context"]["spec"]["registry_instruction"],
                                )
                            except (ValueError, KeyError, TypeError, OSError) as err:
                                effects = {
                                    "reviewed_levels": [],
                                    "provisional_levels": [],
                                    "intervals": [],
                                    "audit_error": str(err),
                                }
                        okcorrect = [
                            e
                            for e in ev
                            if e["receipt"].get("call") == "correct" and e["receipt"]["executed"]
                        ]
                        prog = {
                            "calls": len(ev),
                            "valid_calls": sum(e["receipt"].get("call") is not None for e in ev),
                            "accepted_calls": sum(bool(e["receipt"]["ok"]) for e in ev),
                            "executed_corrections": len(okcorrect),
                            "rejected_calls": sum(not e["receipt"]["ok"] for e in ev),
                            "verify_calls": sum(e["receipt"].get("call") == "verify" for e in ev),
                            "unknown_verifications": sum(
                                e["receipt"].get("call") == "verify"
                                and not (
                                    e["receipt"]["value"].get("physical_progress", {}).get("association")
                                    == "supported"
                                )
                                for e in ev
                            ),
                            "motion_ticks": sum(e["receipt"]["steps"] for e in okcorrect),
                            "fresh_relocalizations": sum(
                                e["receipt"].get("call") == "inspect" for e in ev[1:]
                            ),
                            "decision_after_verify": sum(
                                e["receipt"].get("call") == "verify"
                                and any(n["receipt"].get("call") == "correct" for n in ev[j + 1 :])
                                for j, e in enumerate(ev)
                            ),
                        }
                    elif tag == "A0":
                        require(r["policy"]["adapter"] is None, "Native reference uses an adapter")
                    if tag == "A5":
                        require(
                            r["policy"].get("adapter_sha256")
                            == policy_identity("recovery")["adapter_sha256"],
                            "Unregistered Full agent variant",
                        )
                    dose = (
                        r.get("requested_hold_steps")
                        if arm == "A1"
                        else r.get("requested_replan_steps") if arm == "A2" else None
                    )
                    tool_log = (
                        lines(folder / "tool_calls.jsonl") if (folder / "tool_calls.jsonl").is_file() else []
                    )
                    rec = {
                        "tool_wall_s": sum(float(c.get("wall_s", 0)) for c in tool_log),
                        "perception_wall_s": sum(
                            float(c.get("wall_s", 0))
                            for c in tool_log
                            if c.get("name") in ("point", "segment")
                        ),
                        **reg,
                        **{
                            x: r[x]
                            for x in (
                                *MATCH,
                                "success",
                                "option_ticks",
                                "suffix_ticks",
                                "wall_s",
                                "end_to_end_s",
                            )
                        },
                        "file": str(f),
                        "sha256": file_sha256(f),
                        "request_id": rid,
                        "generation_id": r["policy_instance"],
                        "dose": dose,
                        "handoff_done": bool(r["handoff"]["done"]),
                        "physical": effects,
                        "programs": prog,
                        "harness": h,
                        "teacher_source": teacher,
                        "code_revision": inv.get("code_revision"),
                        "reward": costed_return(r),
                        "perception_mode": inv.get("perception_mode"),
                        "inference_s": sum(c.get("inference_s", 0.0) for c in r["policy_calls"]),
                        "recovery_tokens": sum(c.get("tokens", 0) for c in r["policy_calls"]),
                    }
                    seen.add(rid)
                    if veto:
                        rec["role"] = veto
                    bucket[k][veto or tag].append(rec)
                except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
                    errors.append({**reg, "error": str(exc)})
    return bucket, errors, pending


def one_state(rows, roles, *, harness=None, teachers=None):
    out = {}
    for tag in roles:
        options = rows.get(tag, [])
        if tag in TEACHERS:
            options = [
                r
                for r in options
                if (not harness or r["harness"] == harness)
                and (not teachers or r["teacher_source"] == teachers[tag])
            ]
        if not options:
            return None
        out[tag] = options[0]
    if len({key(r) for r in out.values()}) != 1:
        return None
    return out


def lock_contract(repo, mode):
    def digests(paths):
        return {p: file_sha256(repo / p) for p in paths}

    return {"perception_mode": mode, "harness": digests((*LITE_COMMON, *MODE_FILES[mode]))}, {
        t: digests(TEACHER_FILES[t]) for t in TEACHERS
    }


def verify_cheap_lock(study, cheap):
    pre = study / "design"
    reg = read(pre / "cheap-training-support.json")
    require(
        cheap.get("immutable_final")
        and cheap["ready"]
        and cheap["chosen"] in CHEAP
        and len(cheap["common"]) == cheap["n"] > 0
        and cheap["registered_originals"] == len(reg["groups"])
        and cheap["support_sha256"] == file_sha256(pre / "cheap-training-support.json")
        and cheap["preregistration_sha256"] == file_sha256(pre / "preregistered.json"),
        "Unverified fixed cheap policy",
    )
    totals = {t: [] for t in CHEAP}
    observed = set()
    for entry in cheap["common"]:
        group = entry["original"]
        state = (entry["instance"], entry["tick"])
        list_ = reg["groups"][group]
        require(
            group not in observed
            and tuple([list_["primary"], *list_["alternates"]][entry["replacement_index"]]) == state,
            "Repeated original task or changed cheap calibration boundary",
        )
        observed.add(group)
        rows = []
        for t in CHEAP:
            stored = entry["arms"][t]
            f = Path(stored["file"])
            r = read(f)
            require(
                file_sha256(f) == stored["sha256"]
                and r["split"] == "train"
                and (r["instance"], r["tick"]) == state
                and r["suite"] + "/" + r["original_task"] == group
                and key(stored) == key(r)
                and r["official_final_success"] == r["success"],
                "Changed same-state training calibration measurement",
            )
            rows.append(r)
            totals[t].append((int(r["success"]), float(r["wall_s"])))
        require(len({key(v) for v in rows}) == 1, "Cheap controls used different initial states")
    scores = {
        t: {"successes": sum(a for a, _ in values), "control_wall_s": math.fsum(b for _, b in values)}
        for t, values in totals.items()
    }
    winner = min(CHEAP, key=lambda t: (-scores[t]["successes"], scores[t]["control_wall_s"], CHEAP.index(t)))
    if cheap["contract"]["perception_mode"] == "physical_fusion":
        file = pre / "formal-fusion-contract.json"
        locked = read(file)
        require(
            cheap.get("formal_interface_sha256") == file_sha256(file)
            and locked["harness"] == cheap["contract"]
            and locked["ranked_geometry"] == cheap["teachers"]
            and locked["extra_geometry"] == cheap["extra_geometry_sources"],
            "Changed pre-evaluation fusion interface",
        )
    require(
        cheap["scores"] == scores and cheap["chosen"] == winner,
        "The deployable fixed policy differs from the training ranking",
    )
    return winner


def freeze_cheap(study, mode, out, *, partial=False):
    if Path(out).is_file():
        existing = read(Path(out))
        if existing.get("immutable_final"):
            require(not partial, "Cannot overwrite a frozen deployable policy with a progress snapshot")
            require(
                existing["contract"]["perception_mode"] == mode, "A different interface was already frozen"
            )
            verify_cheap_lock(study, existing)
            return existing
    pre = study / "design"
    register = declare_support(study, pre / "cheap-training-support.json")
    cases = sampled(study, [pre / "study-cohort.json"])
    tr = {tuple(x) for g in register["groups"].values() for x in [g["primary"], *g["alternates"]]}
    require(all(cases[k]["split"] == "train" for k in tr), "Nontrain cheap selection")
    selected = {k: cases[k] for k in tr}
    pin_captures(study, selected)
    buckets, errors, pending = inventory(study, selected, mode, cheap_only=True)
    contract, teachers = lock_contract(RUA_ROOT, mode)
    formal = None
    if mode == "physical_fusion":
        f = pre / "formal-fusion-contract.json"
        formal = read(f)
        require(
            formal["harness"] == contract
            and formal["signature"] == fingerprint(contract)
            and formal["ranked_geometry"] == teachers
            and formal["registered_support_sha256"] == file_sha256(pre / "cheap-training-support.json")
            and formal["preregistered_sha256"] == file_sha256(pre / "preregistered.json"),
            "Executable fusion harness or teacher has changed since the pre-evaluation freeze",
        )
    err = Counter(
        (e["instance"], e["tick"], e["role"])
        for e in errors
        if "renderer" in e["error"].lower() or "restore" in e["error"].lower()
    )
    rows = []
    unsupported = []
    for group, c in register["groups"].items():
        found = False
        last_error = None
        for i, ref in enumerate([c["primary"], *c["alternates"]]):
            k = tuple(ref)
            hits = one_state(buckets[k], CHEAP, harness=contract, teachers=teachers)
            if hits:
                rows.append(
                    {
                        "instance": k[0],
                        "tick": k[1],
                        "original": group,
                        "replacement_index": i,
                        "arms": {t: hits[t] for t in CHEAP},
                    }
                )
                found = True
                break
            # A fallback can replace only a genuinely failed scheduled attempt or an explicitly unreached capture.
            missing = [
                t for t in CHEAP if not one_state(buckets[k], [t], harness=contract, teachers=teachers)
            ]
            capture = list((study / "capture").glob("*/" + ref[0] + "/result.json"))
            unreachable = any(
                read(f).get("live_boundary_archive", {}).get(str(k[1])) == "unreached" for f in capture
            )
            matching_parts = [one_state(buckets[k], [t], harness=contract, teachers=teachers) for t in CHEAP]
            divergent = (
                not missing and len({key(part[t]) for part, t in zip(matching_parts, CHEAP) if part}) > 1
            )
            # Once one registered treatment on this state has exhausted its only
            # restoration retry, other pending treatments cannot repair the six-way pair.
            technical = divergent or any(
                err[(k[0], k[1], t)] >= 2
                and not any((q["instance"], q["tick"], q["role"]) == (k[0], k[1], t) for q in pending)
                for t in missing
            )
            last_error = dict(
                original=group,
                instance=k[0],
                tick=k[1],
                missing=missing,
                technical=technical,
                native_proposal_mismatch=divergent,
                unreached=unreachable,
            )
            if not (unreachable or technical):
                break
        if not found:
            unsupported.append(last_error)
    scores = {
        t: {
            "successes": sum(r["arms"][t]["success"] for r in rows),
            "control_wall_s": math.fsum(r["arms"][t]["wall_s"] for r in rows),
        }
        for t in CHEAP
    }
    winner = (
        min(CHEAP, key=lambda t: (-scores[t]["successes"], scores[t]["control_wall_s"], CHEAP.index(t)))
        if rows
        else None
    )
    blocked = any(not (r["technical"] or r["unreached"]) for r in unsupported)
    ready = bool(rows) and not blocked
    result = dict(
        scope="training_cheap_before_development",
        formal_interface_sha256=file_sha256(pre / "formal-fusion-contract.json") if formal else None,
        extra_geometry_sources=formal["extra_geometry"] if formal else {},
        registered_originals=len(register["groups"]),
        n=len(rows),
        ready=ready,
        immutable_final=bool(ready and not partial),
        chosen=winner if ready else None,
        provisional=winner,
        scores=scores,
        common=rows,
        unscored=unsupported,
        contract=contract,
        teachers=teachers,
        preregistration_sha256=file_sha256(pre / "preregistered.json"),
        support_sha256=file_sha256(pre / "cheap-training-support.json"),
        errors=errors,
        pending=pending,
    )
    if not partial:
        require(ready, "Unfinished training control groups: use --status for coverage without locking")
    save(out, result, immutable=not partial)
    return result


def effective_dose(r, base):
    if r["dose"] is not None:
        return r["dose"]
    return min(base["option_steps"], r["tick_budget"] - base["suffix_steps"])


def eligible_state(rows, cheap, budget, frozen):
    reg = one_state(rows, CHEAP, harness=cheap["contract"], teachers=cheap["teachers"])
    student = [r for r in rows.get("candidate", []) if r["harness"] == cheap["contract"]]
    if not reg or not student:
        return None
    s = student[0]
    if key(s) != key(reg["A0"]):
        return None
    before = reg["A0"]
    dose = s["option_ticks"]
    confirmed = []
    unscored = []
    cheap_consistent = {}
    for t in CHEAP:
        options = [r for r in rows[t] if key(r) == key(before)]
        if t in TEACHERS:
            options = [
                r
                for r in options
                if r["harness"] == cheap["contract"] and r["teacher_source"] == cheap["teachers"][t]
            ]
        cheap_consistent[t] = not any(x["success"] for x in options)
    extra_veto = {}
    needs_extra = []
    required_veto = (
        FUSION_VETO if cheap["contract"].get("perception_mode") == "physical_fusion" else EXTRA_VETO
    )
    for variant in sorted(set(required_veto) | {name[5:] for name in rows if name.startswith("veto:")}):
        extra = [
            r
            for r in rows.get("veto:" + variant, [])
            if key(r) == key(before) and r["harness"] == cheap["contract"]
        ]
        extra_veto[variant] = extra
        required_extra = cheap.get("extra_geometry_sources", {}).get(variant)
        known = [r for r in extra if not required_extra or r["teacher_source"] == required_extra]
        if variant in required_veto and not known:
            needs_extra.append(variant)
        if any(r["success"] for r in extra):
            cheap_consistent["veto:" + variant] = False

    def paired_doses(trial):
        evidence = []
        missing = []
        for ctrl, extra in (("A1", "duration_hold"), ("A2", "duration_replan")):
            calls = [
                r
                for r in [*rows.get(ctrl, []), *rows.get(extra, [])]
                if key(r) == key(before) and effective_dose(r, budget) == trial["option_ticks"]
            ]
            if any(r["success"] for r in calls):
                return False, [], calls
            genuine = [
                r
                for r in calls
                if r["option_ticks"] == trial["option_ticks"]
                and r["suffix_ticks"] > 0
                and not r["handoff_done"]
            ]
            if not genuine:
                missing.append(ctrl)
            evidence.extend(genuine)
        return not missing, missing, evidence

    matched_primary, unscored, confirmed = paired_doses(s)
    true_motion = bool(s["physical"]["reviewed_levels"])
    action_window = s["programs"].get("motion_ticks", 0) > 0 and dose > 0
    outcome = s["success"] and not s["handoff_done"] and s["suffix_ticks"] > 0 and not before["success"]
    geometry_complete = all(not r["physical"].get("audit_error") for t, r in reg.items() if t in TEACHERS)
    candidate = outcome and action_window and all(cheap_consistent.values())
    reps = [r for r in student[1:] if key(r) == key(before) and r["request_id"] != s["request_id"]]
    reps_ok = bool(reps) and all(
        r["success"]
        and not r["handoff_done"]
        and r["suffix_ticks"] > 0
        and r["option_ticks"] > 0
        and r["programs"].get("motion_ticks", 0) > 0
        and r["physical"]["reviewed_levels"]
        and paired_doses(r)[0]
        for r in reps
    )
    remembered = s["state_hash"] in frozen["train_states"]
    # An unverified target or an expensive no-op alone is not a negative intervention.
    # For a preserved official success, require an actual, semantically verified
    # counterproductive motor interval as well as a lower measured deployment return.
    counterproductive = []
    for interval in s["physical"].get("intervals", []):
        task_match = interval.get("task_relevance") in ("intended_target", "justified_subtask")
        identified = bool(interval.get("semantic_reviews")) and all(
            r["semantic_target"] == "supported" and r["target_four_frames"]
            for r in interval["semantic_reviews"]
        )
        if (
            task_match
            and identified
            and interval["control_steps"] > 0
            and any(interval["original_levels"][lv]["status"] == "contradicted" for lv in ("L2", "L3", "L4"))
        ):
            counterproductive.append(interval["sha256"])
    negative_type = None
    if before["success"] and action_window and not s["physical"].get("audit_error"):
        if not s["success"]:
            negative_type = "lost_native_success"
        elif counterproductive and s["wall_s"] > before["wall_s"] and s["reward"] < before["reward"]:
            negative_type = "verified_failed_object_correction_with_deployment_loss"
    return dict(
        primary=s,
        controls=reg,
        deployable=reg[cheap["chosen"]],
        first_exclusive=bool(candidate),
        physical_reviewed=true_motion,
        level_tags=s["physical"]["reviewed_levels"],
        matched_duration_missing=unscored,
        extra_geometry=extra_veto,
        extra_geometry_missing=needs_extra,
        matched_duration=confirmed,
        repeat_duration_evidence=[
            {
                "request_id": r["request_id"],
                "dose": r["option_ticks"],
                "matched": paired_doses(r)[0],
                "missing": paired_doses(r)[1],
            }
            for r in reps
        ],
        student_repeats=reps,
        training_state=remembered,
        cheap_all_fail=cheap_consistent,
        positive=bool(
            candidate
            and true_motion
            and geometry_complete
            and not needs_extra
            and matched_primary
            and not unscored
            and not any(r["success"] for r in confirmed)
            and reps_ok
            and not remembered
        ),
        negative=negative_type is not None,
        negative_type=negative_type,
        negative_physical_proofs=counterproductive,
    )


def analyze(study, checkpoint, cheap_file, report_out):
    d = design(study)
    cheap = read(cheap_file)
    require(
        cheap["ready"]
        and cheap.get("immutable_final")
        and cheap["chosen"] in CHEAP
        and cheap["preregistration_sha256"] == file_sha256(study / "design/preregistered.json")
        and cheap["support_sha256"] == file_sha256(study / "design/cheap-training-support.json"),
        "No registered frozen cheap policy",
    )
    verify_cheap_lock(study, cheap)
    mode = cheap["contract"]["perception_mode"]
    frozen = freeze_student(checkpoint, mode)
    frozen.update(
        harness=cheap["contract"],
        teacher_sources=cheap["teachers"],
        formal_interface_sha256=cheap.get("formal_interface_sha256"),
        extra_geometry_sources=cheap.get("extra_geometry_sources", {}),
        cheap_sha256=file_sha256(cheap_file),
        split_sha256=file_sha256(study / "design/study-cohort.json"),
    )
    # Report train/dev only; later independent scoring uses a separate roster after the gate decision.
    primary_cases = sampled(study, [study / "design/development-panel.json"])
    enrollments = [study / "design/study-cohort.json"]
    for name in (
        "pre-release-cohort.json",
        "release-curriculum.json",
        "partial-placement.json",
        "grasp-curriculum.json",
        "discrimination-panel.json",
    ):
        f = study / "design" / name
        if f.is_file():
            enrollments.append(f)
    cohort = sampled(study, enrollments)
    cases = dict(primary_cases)
    # Expand the exploratory gate with all already-enrolled states assigned this student,
    # including training-stage repairs. Joining uses recorded assignments, not outcomes.
    for file in sorted((study / "queues").glob("*.json"), key=lambda q: (q.stat().st_mtime_ns, q.name)):
        if file.stem.lower().startswith(("sealed", "final-", "test-", "heldout-")):
            continue
        for entry in read(file):
            opts = entry["args"]
            if "--lite-checkpoint" not in opts or Path(flag(opts, "--lite-checkpoint")).resolve() != Path(
                frozen["checkpoint"]
            ):
                continue
            fork = Path(entry["fork"]).resolve()
            if not fork.is_relative_to((study / "capture").resolve()):
                continue
            k = (fork.parents[2].name + "/" + fork.parents[1].name, int(fork.name))
            if k in cohort:
                cases.setdefault(k, {**cohort[k], "fork_path": str(fork)})
    pin_captures(study, primary_cases)
    for k in primary_cases:
        if "fork_path" in primary_cases[k]:
            cases[k] = {**cases[k], "fork_path": primary_cases[k]["fork_path"]}
    frozen["gate_cohorts_sha256"] = {str(p): file_sha256(p) for p in enrollments}
    rows, errors, pending = inventory(study, cases, mode, frozen=frozen, review_map=proof_index(study))
    states = []
    accepted = []
    negative = []
    paired = []
    incomplete = []
    for k, c in cases.items():
        x = eligible_state(rows[k], cheap, d["budget"], frozen)
        suite, orig = c["suite"], c["base_task"]
        group = suite + "/" + orig
        if not x:
            incomplete.append(
                {
                    "instance": k[0],
                    "tick": k[1],
                    "missing": [t for t in (*CHEAP, "candidate") if not rows[k].get(t)],
                    "issue": "missing or different start/budget/registered implementation",
                }
            )
            continue
        r = x["primary"]
        state = dict(
            instance=k[0],
            tick=k[1],
            original=group,
            suite=suite,
            split=c["split"],
            fixed_panel=k in primary_cases,
            **x,
        )
        states.append(state)
        if x["positive"]:
            accepted.append(state)
        if x["negative"]:
            negative.append(state)
        paired.append(
            dict(
                state_hash=r["state_hash"],
                fork=r["fork"],
                split=c["split"],
                original=group,
                tick=k[1],
                advantage=r["reward"] - x["controls"]["A0"]["reward"],
                student_sha256=frozen["adapter_sha256"],
            )
        )
    panel_states = [r for r in states if r["fixed_panel"]]
    metrics = {}
    for t in (*CHEAP, "registered_cheap", "oracle"):

        def success(s):
            if t == "oracle":
                return any(v["success"] for v in s["controls"].values())
            return (s["deployable"] if t == "registered_cheap" else s["controls"][t])["success"]

        metrics[t] = paired_effect(
            [(s["primary"]["success"], success(s), s) for s in panel_states], len(primary_cases)
        )
    for role in ("S5", "A5"):
        compared = []
        for s in panel_states:
            expected = s["primary"]
            key_ = s["instance"], s["tick"]
            baseline = next(
                (
                    v
                    for v in rows[key_].get(role, [])
                    if key(v) == key(expected) and (role == "A5" or v["harness"] == cheap["contract"])
                ),
                None,
            )
            if baseline:
                compared.append((expected["success"], baseline["success"], s))
        metrics[role] = paired_effect(compared, len(primary_cases))
    pos = [
        dict(
            instance=s["instance"],
            state_hash=s["primary"]["state_hash"],
            original=s["original"],
            split=s["split"],
        )
        for s in accepted
    ]
    neg = [
        dict(
            instance=s["instance"],
            state_hash=s["primary"]["state_hash"],
            original=s["original"],
            split=s["split"],
            kind=s["negative_type"],
            physics_sha256=s["negative_physical_proofs"],
        )
        for s in negative
    ]
    arm_stats = {}
    for role in (*CHEAP, "candidate", "S5", "A5", "TA"):
        available = []
        for k, c in primary_cases.items():
            vals = rows[k].get(role, [])
            if role in TEACHERS:
                vals = [
                    v
                    for v in vals
                    if v["harness"] == cheap["contract"] and v["teacher_source"] == cheap["teachers"][role]
                ]
            elif role in ("candidate", "S5"):
                vals = [v for v in vals if v["harness"] == cheap["contract"]]
            if vals:
                available.append(vals[0])
        arm_stats[role] = {
            "episodes": len({v["instance"] for v in available}),
            "states": len(available),
            "originals": len(
                {
                    (
                        cases[(v["instance"], v["tick"])]["suite"],
                        cases[(v["instance"], v["tick"])]["base_task"],
                    )
                    for v in available
                }
            ),
            "success": sum(v["success"] for v in available),
            "motion_states": sum(v["option_ticks"] > 0 for v in available),
            "verified_local_levels": {
                l: sum(l in v["physical"]["reviewed_levels"] for v in available)
                for l in ("L1", "L2", "L3", "L4")
            },
            "physical_steps": sum(v["option_ticks"] for v in available),
            "wall_s": sum(v["wall_s"] for v in available),
            "inference_s": sum(v["inference_s"] for v in available),
            "perception_s": sum(v["perception_wall_s"] for v in available),
            "recovery_tokens": sum(v["recovery_tokens"] for v in available),
            "programs": dict(sum((Counter(v["programs"]) for v in available), Counter())),
            "files": [v["file"] for v in available],
        }
    by_split = {}
    for part in ("train", "dev"):
        subset = [s for s in panel_states if s["split"] == part]
        n = sum(c["split"] == part for c in primary_cases.values())
        by_split[part] = {
            tag: paired_effect(
                [(s["primary"]["success"], s["controls"][tag]["success"], s) for s in subset], n
            )
            for tag in ("A0", cheap["chosen"])
        }
    out = dict(
        study=str(study),
        arm_statistics=arm_stats,
        train_dev=by_split,
        preregistration_sha256=cheap["preregistration_sha256"],
        cheap_policy=cheap["chosen"],
        cheap_file=str(cheap_file.resolve()),
        frozen=frozen,
        enrolled=len(primary_cases),
        gate_enrolled=len(cases),
        panel_complete=len(panel_states),
        states=states,
        missing=incomplete,
        errors=errors,
        pending=pending,
        comparisons=metrics,
        positives=pos,
        negative_states=neg,
        triggers_to_confirm=[
            {
                "instance": s["instance"],
                "tick": s["tick"],
                "split": s["split"],
                "fork": s["primary"]["fork"],
                "steps": s["primary"]["option_ticks"],
                "dose_missing": s["matched_duration_missing"],
                "geometry_missing": s["extra_geometry_missing"],
                "needs_repeat": not s["student_repeats"],
                "needs_public_review": not s["physical_reviewed"],
            }
            for s in states
            if s["first_exclusive"] and not s["positive"]
        ],
        positive_originals=sorted({s["original"] for s in pos}),
        paired_states=paired,
    )
    save(report_out, out)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    for n in ("declare", "freeze-cheap", "student"):
        sub = sp.add_parser(n)
        sub.add_argument("--study", type=Path, required=True)
        sub.add_argument("--out", type=Path, required=True)
        if n == "freeze-cheap":
            sub.add_argument("--perception-mode", required=True, choices=MODE_FILES)
            sub.add_argument(
                "--status", action="store_true", help="Coverage snapshot while waiting; cannot pass the gate"
            )
        if n == "student":
            sub.add_argument("--checkpoint", required=True, type=Path)
            sub.add_argument("--cheap", required=True, type=Path)
    a = p.parse_args(argv)
    study = a.study.resolve()
    if a.action == "declare":
        result = declare_support(study, a.out)
    elif a.action == "freeze-cheap":
        result = freeze_cheap(study, a.perception_mode, a.out, partial=a.status)
    else:
        result = analyze(study, a.checkpoint, a.cheap, a.out)
    print(
        json.dumps(
            {k: result[k] for k in ("n", "enrolled", "ready", "chosen", "positive_originals") if k in result}
        )
    )


if __name__ == "__main__":
    main()
