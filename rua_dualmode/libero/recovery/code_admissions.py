"""Release physically executed teacher programs with separate outcome and training ledgers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import math
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_units import literal_call, supervision
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.recovery import code_guard_teacher as code_guard_teacher; from rua_dualmode.libero.recovery import code_teacher as code_teacher
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.benchmark.libero_plus.config import MATRIX, fingerprint, policy_identity, require_permit
from rua_dualmode.libero.state_forking.lite import design, start_digest
from rua_dualmode.training.lite_admissions import audit_observations, audit_session, digest, key, label_quality, lines, load, public_tool_log, write_rows


def insist(condition, reason):
    if not condition:
        raise ValueError(reason)


def registered_source(job):
    if job.get("guard_repair"):
        g = job["guard_repair"]
        insist(job.get("source_model")==code_guard_teacher.FAMILY and not job.get("skill_teacher")
               and digest(Path(g["file"]))==g["sha256"]==job["enrollment_sha256"], "Changed guard repair enrollment")
        return code_guard_teacher.FAMILY
    if job.get("skill_teacher"):
        return job["skill_teacher"]["rule"]["version"]
    source = job.get("source_model", code_teacher.SOURCE_MODEL)
    insist(source in code_teacher.SOURCE_MODELS, "Unknown registered deterministic program teacher")
    return source


def enroll(manifests):
    """Read only pre-registered training/development folds before opening any sensor file."""
    for manifest in manifests:
        if manifest.name == "cases.json":
            queue = manifest.parent
            insist(queue.parent.name == "queues", "Expected dedicated Code queue")
            record = next((p for p in (queue/"teacher.done",queue/"teacher.failed",queue/"teacher.active") if p.is_file()), None)
            insist(record is not None, "Missing dedicated lane enrollment")
            job = load(record)
            insist(job["cases_sha256"] == digest(manifest), "Modified dedicated lane enrollment")
            jobs = [(queue.parent.parent/"teacher"/queue.name, queue/"public", manifest, registered_source(job))]
        else:
            jobs = []
            for job in load(manifest):
                args = job["specification"]["args"]
                jobs.append((Path(job["out"]),Path(job["spool"]),Path(args[args.index("--cases")+1]),registered_source(job)))
        for output, mailbox, cases, source_model in jobs:
            for case in load(cases):
                fork = Path(case["fork"]).resolve()
                meta = load(fork / "fork.json")["context"]
                spec = meta["spec"]
                split = split_for(spec["suite"], spec["original_task"])
                insist(split in {"train", "dev"} and meta["split"] == split, "Unenrolled original task")
                yield fork, output.resolve() / case["name"] / "TA", mailbox.resolve(), source_model


def protocol_ineligible(folder, fork, spool, source_model, library=None):
    """Certify the pre-arm design refusal from a terminal dedicated teacher batch."""
    folder, fork, spool = map(lambda p: Path(p).resolve(), (folder, fork, spool))
    case_dir = folder.parent
    stops = case_dir / "interruptions.json"
    reason = "No room for a local correction plus the reserved native continuation"
    if not stops.is_file() or load(stops) != [{"arm":"TA", "error":repr(ValueError(reason))}]:
        return None
    queue = spool.parent
    study = queue.parent.parent
    cohort = study/"teacher"/queue.name
    insist(folder.name=="TA" and case_dir.parent==cohort and queue.parent.name=="queues"
           and spool==queue/"public","Different teacher wave")
    marker=queue/"teacher.failed"; cases_file=queue/"cases.json"
    insist(marker.is_file() and not any((queue/f).exists() for f in ("teacher.done","teacher.active")),
           "Missing terminal failed teacher batch")
    job=load(marker)
    regfile=study/"services"/queue.name/"registration.json";reg=load(regfile)
    enrollment=Path(reg["enrollment"])
    insist(reg["args"]["name"]==queue.name and digest(enrollment)==reg["sha256"]==job["enrollment_sha256"]
           and digest(cases_file)==job["cases_sha256"] and registered_source(job)==source_model
           and job["identity"]["identity"]==policy_identity("native"), "Unbound teacher, cases or native policy")
    skill=job.get("skill_teacher")
    role="Skill-Teacher" if skill else "Guard-Repair-Teacher" if job.get("guard_repair") else "Program-Teacher"
    insist(reg["args"]["variant"]==role and job.get("source_model",source_model)==source_model,
           "Changed registered teacher role or source")
    if skill:
        from rua_dualmode.libero.evaluation.code_skill_teacher import contract
        insist(library is not None and skill["rule"]==contract(library), "Wrong frozen skill selection")
    else:
        insist(library is None,"Unexpected skill library")
    cases=load(cases_file)
    enrolled=[Path(x["fork"]).resolve() for x in load(enrollment)]
    roster=[Path(x["fork"]).resolve() for x in cases]
    insist(len(roster)==len(set(roster)) and len(enrolled)==len(roster) and set(enrolled)==set(roster)
           and len({x["name"] for x in cases})==len(cases) and fork in roster,"Changed or duplicate original enrollment")
    case=cases[roster.index(fork)]
    insist(case["name"]==case_dir.name and "--arms" in case["args"],"Unbound case directory")
    meta=load(fork/"fork.json"); spec=meta["context"]["spec"]; split=meta["context"]["split"]
    instance=f"{spec['suite']}/{spec['instance_id']}"
    insist(fingerprint(meta)==(fork/"fork.sha256").read_text() and split==split_for(spec["suite"],spec["original_task"])
           and split in ("train","dev") and spec["max_ticks"]==MATRIX["max_ticks"][spec["suite"]]
           and case_dir.name==f"{spec['suite']}-{spec['instance_id']}-{meta['step']}","Changed fork or official horizon")
    invocation=case_dir/"invocation.json";inv=load(invocation); argv=inv["arguments"]
    batch=cohort/"batch.jsonl"; terminated=lines(batch)
    def flag(args,name):
        insist(args.count(name)==1,"Missing or repeated invocation flag: "+name)
        return args[args.index(name)+1]
    found={Path(flag(b["argv"],"--fork")).resolve():b for b in terminated}
    insist(len(found)==len(terminated)==len(cases) and found.keys()==set(roster),
           "Batch lacks a terminal record for each assigned fork")
    failure=found[fork]
    insist(failure["argv"]==argv and failure["completed"] is False and failure.get("error")
           and Path(flag(argv,"--out")).resolve()==case_dir and Path(inv["fork"]).resolve()==fork
           and inv["arms"]==["TA"] and flag(argv,"--arms")=="TA" and inv["instance"]==instance
           and inv["perception_mode"]==flag(argv,"--perception-mode")=="physical_fusion"
           and Path(flag(argv,"--teacher-room")).resolve()==spool and argv[-len(case["args"]):]==case["args"]
           and inv["teacher"]["kind"]=="interactive_codex" and inv["teacher"]["module"]=="rua_dualmode.libero.agent_harness.lite_session_teacher",
           "Terminal failure differs from registered Lite invocation")
    # design() runs before the arm directory is created, before restoration, tools or scoring.
    insist(not folder.exists() and not any((case_dir/n).exists() for n in ("result.json","executed_actions.npy",
           "code_attempts.jsonl","lite_calls.jsonl","session_teacher.jsonl","ticks.jsonl")),
           "Budget refusal conflicts with evidence of a started arm")
    cap=int(flag(argv,"--option-steps"));calls=int(flag(argv,"--program-calls"));suffix=int(flag(argv,"--suffix-steps"))
    replan=int(flag(argv,"--replan-steps")) if "--replan-steps" in argv else 2
    try:
        design(meta,job["identity"]["identity"],option_steps=cap,program_calls=calls,suffix_steps=suffix,replan_steps=replan)
    except ValueError as exc:
        insist(str(exc)==reason,"A different protocol check failed")
    else:
        raise ValueError("The registered recovery protocol had sufficient horizon")
    remaining=spec["max_ticks"]-meta["step"]
    insist(0<=remaining<=suffix,"Negative or sufficient remaining episode horizon")
    return dict(status="protocol_ineligible",source=str(folder),fork=str(fork),instance=instance,state_id=start_digest(meta),
                split=split,suite=spec["suite"],original_task=spec["original_task"],source_model=source_model,
                library_sha256=library.digest if library else None,reason=reason,official_max_ticks=spec["max_ticks"],
                tick=meta["step"],remaining_official_steps=remaining,reserved_suffix_steps=suffix,
                option_step_cap=cap,program_call_cap=calls,official_final_success=None,physical_steps=0,
                evidence_sha256={str(p):digest(p) for p in (marker,regfile,enrollment,cases_file,stops,invocation,batch,fork/"fork.json")})


def control_index(ledger):
    """Use the old ledger as an index only. Audit every control selected for comparison."""
    by_fork = defaultdict(set)
    for entry in lines(ledger):
        if entry.get("split") not in {"train", "dev"} or entry.get("status") != "valid":
            continue
        if entry.get("arm") in {"A0", "A1", "A2", "A3", "A4"}:
            by_fork[entry["fork"]].add(entry["path"])
        for arm in entry.get("controls", {}).values():
            by_fork[entry["fork"]].update(c["path"] for c in arm["runs"])
    return by_fork


def controls_for(result, candidates):
    controls = defaultdict(list)
    for name in sorted(candidates):
        folder = Path(name)
        path = folder / "result.json"
        info = load(path)
        if info["arm"] not in {"A0", "A1", "A2", "A3", "A4"} or key(info) != key(result):
            continue
        # Include distinct geometry teachers by identity; "A3" need not be the original cheap baseline.
        info = audit_arm(path)
        controls[info["arm"]].append({"source": str(folder), "success": info["success"],
            "teacher": info.get("teacher"), "variant": info["policy"].get("adapter_variant"),
            "option_ticks": info["option_ticks"], "sha256": digest(path)})
    return dict(controls)


def template_parameters(events, target):
    for event in events:
        name, args = parse_call(event["program"])
        if name != "correct":
            continue
        if args["target"] != target or args["operation"] not in {"gripper", "delta"}:
            return None
        _, params, _ = literal_call(supervision("S5", event["program"]))
        return {k: params[k] for k in ("operation", "parameters", "max_steps")}
    return None


def replay(source, target, segment, *, library=None, skill_calls=None):
    """Bind each interpreted instruction to an independently logged live physical tool receipt."""
    session = ProgramSession(source, target=target, skills=library)
    aliases = []
    receipt = None
    for event in segment:
        call = session.next_call(receipt)
        insist(call is not None and parse_call(call) == parse_call(event["program"]),
               "Source execution differs from the physical action log")
        receipt = event["receipt"]
        if session.current_skill is not None:
            aliases.append({"turn":event["turn"],"skill":session.current_skill})
    if skill_calls is not None:
        insist(aliases == skill_calls, "Nested skill calls disagree with source replay")
    return session.next_call(receipt) is None


def public_attempts(folder, spool):
    exchanges = lines(folder / "session_teacher.jsonl")
    rooms = {Path(e["request"]).resolve().parents[1] for e in exchanges}
    insist(len(rooms) == 1, "Multiple program generations share a physical session")
    room, = rooms
    insist(room.is_relative_to(spool), "Unbound teacher mailbox")
    return room, lines(room / "code_attempts.jsonl")


def verify_skill_choice(room, library, attempts, n, before):
    from rua_dualmode.libero.evaluation.code_skill_teacher import SkillTeacher, contract

    rule = load(room / "skill_teacher_rule.json")
    insist(rule == contract(library), "Frozen library or public skill selection rule changed")
    observed = lines(room / "skill_teacher_choices.jsonl")
    with tempfile.TemporaryDirectory() as tmp:
        driver = SkillTeacher(Path(tmp), library, rule)
        driver.attempts = attempts[:n]
        obs = SimpleNamespace(instruction=before["instruction"],proprio=before["proprio"])
        pair, model, _ = driver._generate(obs,before["executed_actions"],before["turns"])
        choice, = lines(Path(tmp)/"skill_teacher_choices.jsonl")
    insist(choice == observed[n] and len(observed) == len(attempts) and model == attempts[n]["source_model"],
           "Skill choice differs from public pre-decision input")
    return pair


def audit_guard_binding(folder,room,spool,result,decisions,attempts):
    evidence = load(room/"guard_replay.json")
    queue = spool.parent
    marker = next(p for p in (queue/"teacher.done",queue/"teacher.failed",queue/"teacher.active") if p.is_file())
    registration = load(marker)
    insist(registered_source(registration)==code_guard_teacher.FAMILY, "Missing guard repair preregistration")
    reg = registration["guard_repair"]
    bindings = [b for b in load(Path(reg["file"])) if Path(b["fork"]).resolve()==Path(result["fork"]).resolve()]
    insist(len(bindings)==1,"No unique registered original fork")
    binding, = bindings
    key=code_guard_teacher.saved_signature(folder,decisions[0])
    insist(key==evidence["public_request_sha256"] and
           (binding["state_hash"],binding["split"],binding["original_task"])==
           (result["state_hash"],result["split"],result["original_task"]), "Live initial state differs from enrollment")
    if key!=binding["request_sha256"]:
        insist(evidence["status"]=="public_input_unmatched" and not attempts and evidence["binding"] is None
               and result["option_ticks"]==0, "Unmatched public input issued a program")
        return None
    insist(evidence["status"]=="public_input_exact" and evidence["binding"]==binding and attempts
           and result["design_sha256"]==binding["design_sha256"],"Guard replay changed selection or option budget")
    original = Path(binding["origin_arm"])
    archived, = lines(original/"code_attempts.jsonl")
    original_result=audit_arm(original/"result.json")
    request,=[x for x in original_result["policy_calls"] if x["id"]==binding["origin_request_id"]]
    insist(archived["request_id"]==binding["origin_request_id"] and request["mode"]=="CODE" and request["ok"]
           and request["raw_program"]==archived["source"]==code_guard_teacher.read_source(binding)
           and original_result["policy"]["adapter_sha256"]==archived["source_model"]==binding["origin_model"]
           and key==code_guard_teacher.saved_signature(original,lines(original/"lite_decisions.jsonl")[0]),
           "Could not reconstruct the archived student model response")
    return binding


def extract(folder, fork, spool, index, library=None, *, source_model=code_teacher.SOURCE_MODEL):
    is_guard = source_model==code_guard_teacher.FAMILY
    expected_models = (*code_teacher.SOURCE_MODELS,code_guard_teacher.FAMILY) if library is None else ("deterministic_public_skill_teacher_v1",)
    insist(source_model in expected_models, "Teacher registration differs from admission mode")
    file = folder / "result.json"
    r = audit_arm(file)
    insist(Path(r["fork"]).resolve() == fork and r["arm"] == "TA", "Live fork differs from enrollment")
    events = lines(folder / "option_events.jsonl")
    decisions = lines(folder / "lite_decisions.jsonl")
    audit_session(folder, decisions)
    audit_observations(folder, r, decisions, events)
    receipts = lines(folder / "lite_calls.jsonl")
    insist(len(receipts) == len(events), "Incomplete raw physical calls")
    for rec, e in zip(receipts, events):
        insist((rec["program"], rec["before_tick"], rec["after_tick"]) == (e["program"], e["tick"], e["after_tick"])
               and all(rec[k] == v for k, v in e["receipt"].items()), "Physical receipts disagree")
    room, attempts = public_attempts(folder, spool)
    guard_binding = audit_guard_binding(folder,room,spool,r,decisions,attempts) if is_guard else None
    tool_log = public_tool_log(folder, events)
    motion = {(t["before_tick"], t["after_tick"]): t for t in tool_log
              if t["name"] in {"move_to", "release"} and t["after_tick"] > t["before_tick"]}
    _, effects, _, _, _ = label_quality(events, motion)
    for e in events:
        if e["receipt"]["executed"]:
            insist((e["tick"], e["after_tick"]) in motion, "Missing controller execution")
    controls = controls_for(r, index[str(fork)])
    native = {c["success"] for c in controls.get("A0", [])}
    broken = True in native and not r["success"]
    files = ["result.json", "lite_decisions.jsonl", "lite_calls.jsonl", "option_events.jsonl", "restore-proof.json",
             "ticks.jsonl", "design.json", "session_teacher.jsonl", "executed_actions.npy", "episode.mp4"]
    if (folder / "tool_calls.jsonl").is_file():
        files.append("tool_calls.jsonl")
    raw = {f: digest(folder / f) for f in files}
    raw["code_attempts.jsonl"] = digest(room / "code_attempts.jsonl")
    common = {"source": str(folder), "state_id": r["state_hash"], "instance": r["instance"],
              "original_task": r["original_task"], "suite": r["suite"], "split": r["split"], "fork":str(fork),
              "official_final_success": r["official_final_success"], "suffix_ticks": r["suffix_ticks"],
              "controls": controls, "broken_native_success": broken, "raw_sha256": raw}
    if is_guard:
        raw["guard_replay.json"] = digest(room/"guard_replay.json")
        common["replay_binding"] = guard_binding
        if not guard_binding:
            return [dict(common,status="public_input_unmatched")],[]
    rows, history, audits = [], [], []
    cursor = 0
    for n, attempt in enumerate(attempts):
        first, last = attempt["first_turn"], attempt["last_turn"]
        source, target = attempt["source"], attempt["target"]
        src_hash = hashlib.sha256(source.encode()).hexdigest()
        kind = "generation" if not n else "repair"
        version_model = (code_guard_teacher.REPAIR if n else code_guard_teacher.REPLAY) if is_guard else source_model
        insist(attempt["attempt"] == n and attempt["revision_of"] == (n - 1 if n else None)
               and attempt["source_model"] == version_model and attempt["sample_kind"] == kind
               and src_hash == attempt["code_sha256"] and first == cursor and first <= last + 1 <= len(events),
               "Program source, revision or turn boundary changed")
        path = (room / attempt["source_file"]).resolve()
        insist(path.is_relative_to(room) and digest(path) == src_hash, "Detached teacher source")
        segment = events[first:last+1]
        start, end = attempt["start_mono_s"], attempt["end_mono_s"]
        insist(math.isfinite(start) and math.isfinite(end) and start <= end
               and (not first or events[first-1]["end_mono_s"] <= start)
               and (not segment or end <= segment[0]["start_mono_s"]),
               "Program generation is not between the preceding and next tool")
        entry = dict(common, sample_kind=kind, turn=first, last_turn=last, source_model=attempt["source_model"],
                     program_sha256=src_hash, source_file=str(path), failure_reason=None,
                     prior_program_sha256=audits[-1]["program_sha256"] if n else None,
                     tools=[e["program"] for e in segment], physical_effects=[effects[i] for i in range(first,last+1) if i in effects],
                     option_steps=sum(e["receipt"]["steps"] for e in segment))
        finished = False
        if segment and attempt["validation"]["ok"] and not attempt.get("execution_error"):
            before = decisions[first]
            if is_guard:
                if n:
                    insist(n == 1, "More than one live guard repair")
                    past = [{"program":e["program"], "receipt":e["receipt"]} for e in events[:first]]
                    pair = code_guard_teacher.repair(history[0],guard_binding["target"],past)
                else:
                    pair = code_guard_teacher.read_source(guard_binding),guard_binding["target"]
            elif library is not None:
                pair = verify_skill_choice(room,library,attempts,n,before)
            elif n:
                prompt_events = events[attempts[n-1]["first_turn"]:first]
                observed_turns = [{"program": e["program"], "receipt": e["receipt"]} for e in prompt_events]
                pair = code_teacher.revise_program(before["instruction"], history[-1], observed_turns, source_model=source_model)
            else:
                pair = code_teacher.generate_program(before["instruction"], before["proprio"], before["executed_actions"], source_model=source_model)
            insist(pair == (source, target), "Teacher source differs from causal public generation")
            finished = replay(source, target, segment, library=library, skill_calls=attempt["skill_calls"])
        entry["static_valid"] = bool(attempt["validation"]["ok"])
        entry["source_finished"] = finished
        handoff = bool(segment and segment[-1]["receipt"]["call"] == "return_act")
        abstain = handoff and all(e["receipt"]["call"] not in {"correct","verify"} for e in segment)
        if not finished:
            label = "incomplete_or_invalid"
        elif broken:
            label = "broke_native_success"
        elif entry["physical_effects"] and (handoff or r["official_final_success"]):
            label = "measured_local_response"
        elif abstain and r["option_ticks"] == 0 and native == {True} and r["success"]:
            label = "preserved_native_success_abstention"
        else:
            label = "no_confirmed_response"
        entry["label"] = label
        if not handoff:
            last_rec = segment[-1]["receipt"] if segment else {}
            entry["failure_reason"] = attempt.get("execution_error") or attempt["validation"].get("error") or last_rec.get("error") or "no_verified_response_or_handoff"
        admit = label in {"measured_local_response", "preserved_native_success_abstention"}
        if library is not None:
            entry.update(source_kind=kind, library_sha256=library.digest, skill_calls=attempt["skill_calls"],
                         rule_sha256=digest(room / "skill_teacher_rule.json"),
                         choices_sha256=digest(room / "skill_teacher_choices.jsonl"))
            admit = bool(attempt["skill_calls"]) and label == "measured_local_response"
            if admit:
                entry["sample_kind"] = "skill"
        if is_guard:
            entry["program_origin"] = code_guard_teacher.REPAIR if n else code_guard_teacher.REPLAY
            if not n:
                entry["sample_kind"] = "replay"
                admit = False
        if admit:
            public = decisions[first]
            images = [str((folder / im).resolve()) for im in public["images"]]
            row = {k: public[k] for k in ("instruction","proprio","executed_actions","turns")}
            row.update({k: entry[k] for k in ("suite","original_task","split","state_id","turn","sample_kind")})
            row.update(images=images, program_history=list(history), program=source,
                       template_parameters=template_parameters(segment, target) if not n else None)
            entry["images_sha256"] = [digest(Path(im)) for im in images]
            rows.append((row, entry))
        audits.append(entry)
        history.append(source)
        cursor = last + 1
    # The inherited mailbox consumes one explicit handoff when a function finishes
    # without emitting one. It cannot become a synthesized tool or an SFT target.
    insist(len(events) == cursor or (len(events) == cursor + 1 and events[cursor]["program"] == "return_act('program ended')"),
           "Unattributed physical calls")
    return audits, rows


def export(manifests, ledger, out, *, library=None):
    if out.exists():
        raise FileExistsError(out)
    attempts, rows, sources = [], {"train": [], "dev": []}, []
    index = control_index(ledger)
    seen = set()
    for fork, folder, spool, source_model in enroll(manifests):
        if not (folder / "result.json").is_file():
            ineligible = protocol_ineligible(folder,fork,spool,source_model,library)
            if ineligible is not None:
                attempts.append(ineligible)
                continue
            interrupted = folder / "interrupted.json"
            attempts.append({"source":str(folder), "fork":str(fork), "status":"interrupted" if interrupted.exists() else "pending",
                             "detail":load(interrupted) if interrupted.exists() else None})
            continue
        audited, candidates = extract(folder, fork, spool, index, library, source_model=source_model)
        for row, source in candidates:
            ident = (row["state_id"], row["turn"], source["program_sha256"])
            if ident in seen:
                source["duplicate"] = True
                continue
            seen.add(ident)
            bucket = rows[row["split"]]
            source["row_index"] = len(bucket)
            bucket.append(row)
            sources.append(source)
        attempts.extend(audited)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        stage = Path(scratch) / "dataset"
        stage.mkdir()
        for name, records in [("train",rows["train"]),("dev",rows["dev"]),("sources",sources),("attempts",attempts)]:
            write_rows(stage / (name + ".jsonl"), records)
        meta = {"format":"code-recovery-dataset-v1", "counts":{k:len(v) for k,v in rows.items()},
                "admissions":dict(Counter((s["sample_kind"] + "/" + s["label"]) for s in sources)),
                "original_tasks":{k:sorted({(r["suite"]+"/"+r["original_task"]) for r in v}) for k,v in rows.items()},
                "files":{p.name:digest(p) for p in stage.iterdir()}, "control_ledger_sha256":digest(ledger),
                "registered_batches":{str(p):digest(p) for p in manifests}}
        (stage / "manifest.json").write_text(json.dumps(meta,indent=2,allow_nan=False) + "\n")
        stage.rename(out)
    return meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=Path,nargs="+",required=True)
    p.add_argument("--control-attempts",type=Path,required=True)
    p.add_argument("--permit",type=Path,required=True)
    p.add_argument("--library",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    require_permit(a.permit,"fit")
    library = None
    if a.library:
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        library = FrozenSkillLibrary.load(a.library)
    print(json.dumps(export(a.jobs,a.control_attempts,a.out,library=library),indent=2))


if __name__ == "__main__":
    main()
