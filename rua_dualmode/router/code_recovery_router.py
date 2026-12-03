"""Adapt complete code-program evidence to the existing physical G2 decision and router."""
from rua_dualmode.paths import LITE_RECOVERY_NAME

import argparse
import fcntl
import hashlib
import re
import subprocess
from functools import lru_cache
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, fingerprint, require_permit
from rua_dualmode.libero.evaluation.causal_physical_recovery import FIXED_ACTIONS, MATCH, TEACHERS, TEACHER_FILES, calibrated_views, design, eligible_state, files_contract, flag, inventory, key, lines, local_effect, lock_contract, proof_index, read, require, sampled, save, verify_cheap_lock, verify_fixed_commands, video_check
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import start_digest
from rua_dualmode.router.rl_trigger import decision
from rua_dualmode.libero.state_forking.physical_policy import costed_return

VERSION = "code-recovery-shared-g2-v1"
PHYSICAL_AUTHORITY_REVISION = "69a2a52538f75251c4b10ebc3699bbcf6c8daa41"
CODE = {"Code-C1", "Code-C2", "Code-C3"}
REWARD = {"wall_weight": .05, "wall_normalizer_s": 600, "takeover": .005,
          "tool_cost_per_full_budget": .005, "physical_cost_per_full_budget": .005, "broken_success": .05}


def reward(row, native):
    took = row["arm"] == "A4"
    r = REWARD
    return (float(row["success"]) - r["wall_weight"] * row["wall_s"]/r["wall_normalizer_s"]
            - r["takeover"]*took - r["tool_cost_per_full_budget"]*row["option_calls"]/16
            - r["physical_cost_per_full_budget"]*row["option_ticks"]/128
            - r["broken_success"]*int(took and native["success"] and not row["success"]))


def absolute(p):
    return (ROOT / p).resolve()


def frozen_student(checkpoint, library_path):
    from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
    from rua_dualmode.libero.evaluation.serve_code_recovery import code_identity
    from rua_dualmode.training.code_recovery_dataset import load_release

    ck = absolute(checkpoint)
    lib = FrozenSkillLibrary.load(library_path) if library_path else None
    identity = code_identity(ck, lib)
    variant = identity["adapter_variant"]
    require(variant in CODE, "Only a newly fitted code student can trigger online RL")
    cfg = read(ck.parent/"config.json")
    meta = read(ck/"code_recovery.json")
    db = absolute(cfg["data"])
    require(meta["manifest_sha256"] == cfg["manifest_sha256"] == file_sha256(db/"manifest.json")
            and meta["retention_sha256"] == file_sha256(ck.parent/"retention.json")
            and cfg["variant"] == variant and cfg["contract_sha256"] == meta["contract_sha256"]
            and cfg["base"]["base_sha256"] == identity["base_sha256"]
            and meta["steps"] == cfg["steps"] > 0, "Fit release or retention record changed")
    retention = read(ck.parent/"retention.json")
    require(len(retention) == 16 and len({r["input"] for r in retention}) == 8, "Incomplete ACT retention")
    with np.load(ck.parent/"fixed-actions.npz",allow_pickle=False) as arrays:
        for i, r in enumerate(retention):
            field = ("normalized","osc_pose")[i%2]
            a,b = (arrays[f"{i//2}_{field}_{state}"] for state in ("before","disabled"))
            require(r["output"]==field and a.shape==b.shape==(8,7) and r["equal"] and r["max_abs_diff"]==0
                    and np.isfinite(a).all() and np.array_equal(a,b), "Native ACT outputs changed")
    train, dev, counts = load_release(db,variant,lib,template_matched=cfg["template_matched"])
    require(counts == cfg["counts"] and not (set(cfg["train_groups"]) & set(cfg["dev_groups"])),
            "Training/development supervision changed")
    steps = lines(ck.parent/"fit.jsonl")
    raw = {(r["state_id"],r["turn"],r["sample_kind"]) for r in train}
    require([s["step"] for s in steps] == list(range(1,meta["steps"]+1))
            and all((s["state_id"],s["turn"],s["sample_kind"]) in raw and s["tokens"]>0
                    and np.isfinite(s["nll"]) and np.isfinite(s["grad"]) for s in steps)
            and any(s["grad"]>0 for s in steps), "Missing genuine student gradient updates")
    states = {r["state_id"] for r in train}
    originals = {r["suite"]+"/"+r["original_task"] for r in train}
    if library_path:
        # Any fork used to select or reject a skill was exposed to the library builder.
        for arm in read(library_path)["arms"]:
            s = audit_arm(Path(arm)/"result.json")
            require(s["split"] == "train", "Gate library must freeze before unseen development tasks")
            states.add(s["state_hash"])
            originals.add(s["suite"]+"/"+s["original_task"])
    return dict(checkpoint=str(ck), variant=variant, adapter_sha256=identity["adapter_sha256"],
                base_sha256=identity["base_sha256"], identity=identity, contract_sha256=meta["contract_sha256"],
                fit_sha256=file_sha256(ck.parent/"fit.jsonl"), retention_sha256=file_sha256(ck.parent/"fixed-actions.npz"),
                dataset_sha256=meta["manifest_sha256"], library=str(library_path) if library_path else None,
                library_sha256=file_sha256(library_path) if library_path else None, train_states=sorted(states),
                train_originals=sorted(originals), perception_mode="physical_fusion", policy_family="code"), lib


def assignments(study, checkpoint):
    from rua_dualmode.libero.evaluation.code_recovery_retries import TechnicalAssignments, original_registration, source_path
    cases, branches, registers = {}, defaultdict(list), {}
    registrations = sorted((study/"services").glob("*/registration.json"),
                           key=lambda p:(read(p).get("utc",""),str(p)))
    for file in registrations:
        item = read(file)
        args = item["args"]
        if args.get("variant") not in CODE or args.get("fixed_rules") or args.get("freeze"):
            continue
        ck = source_path(study,args["checkpoint"]) if args.get("checkpoint") else (study/"checkpoints"/args["name"]/"checkpoint").resolve()
        if ck != checkpoint:
            continue
        if original_registration(study,file)!=file.resolve():
            continue
        lineage=TechnicalAssignments(study,file)
        registers.update(lineage.bindings)
        ledger = source_path(study,args["enrollment"])
        require(item["enrollment_sha256"]==file_sha256(ledger), "Code fork assignments changed")
        registers[str(file)] = file_sha256(file)
        registers[str(ledger)] = item["enrollment_sha256"]
        for row in read(ledger):
            fork = absolute(row["fork"])
            meta = read(fork/"fork.json")
            ctx = meta["context"]
            spec = ctx["spec"]
            part = split_for(spec["suite"],spec["original_task"])
            require(ctx["split"]==part and part in ("train","dev"), "Gate cannot use held-out assignments")
            ident = spec["suite"]+"/"+str(spec["instance_id"]), int(fork.name)
            case = dict(suite=spec["suite"],base_task=spec["original_task"],split=part,boundary={"stage":ctx["stage"]},
                        fork_path=str(fork),state_hash=start_digest(meta))
            require(not registers.get(str(fork/"fork.sha256")) or
                    registers[str(fork/"fork.sha256")] == file_sha256(fork/"fork.sha256"), "Conflicting snapshot")
            registers[str(fork/"fork.sha256")]=file_sha256(fork/"fork.sha256")
            require((fork/"fork.sha256").read_text()==fingerprint(meta) and cases.setdefault(ident,case)==case,
                    "Fork is damaged or its enrollment conflicts")
            branches[ident].append(lineage.selected(fork))
    return cases, branches, registers


@lru_cache(maxsize=256)
def archived_sha256(revision, path):
    require(re.fullmatch(r"[0-9a-f]{40}",revision) is not None,"Missing exact invocation Git revision")
    blob=subprocess.check_output(["git","-C",str(ROOT),"show",revision+":"+path])
    return hashlib.sha256(blob).hexdigest()


def student_row(branch, case, library, frozen, review_map):
    from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
    r, prog = audit_program(branch,library)
    inv = read(branch.parent/"invocation.json")
    require(prog["variant"]==frozen["variant"] and r["policy"]==frozen["identity"]
            and inv["library_sha256"]==frozen["library_sha256"] and not inv["fixed_rules_sha256"]
            and r["state_hash"]==case["state_hash"] and absolute(r["fork"])==Path(case["fork_path"]),
            "Mixed checkpoint, fork or library")
    h,_ = files_contract(branch,inv,"physical_fusion","candidate")
    require(h==frozen["harness"], "Code used a different physical tool stack")
    locked=frozen["code_sources"]
    changed={}
    for path, current in locked.items():
        recorded=inv["source_sha256"].get(path)
        require(recorded==archived_sha256(inv["code_revision"],path),
                f"Declared source differs from recorded Git revision: {path}")
        if current != recorded:
            changed[path]={"executed_sha256":recorded,"deployment_sha256":current}
    spec=read(branch/"design.json")
    require((spec["option_steps"],spec["program_calls"],spec["suffix_steps"],spec["replan_steps"])==(128,16,16,2),
            "Code used a different physical budget")
    video_check(branch/"episode.mp4",r["ticks"]+1)
    events=lines(branch/"option_events.jsonl")
    calibrated_views(branch,lines(branch/"lite_decisions.jsonl") if events else [],events)
    effects=local_effect(branch,events,review_map,read(Path(r["fork"])/"fork.json")["context"]["spec"]["registry_instruction"])
    motion=sum(e["receipt"]["steps"] for e in events if e["receipt"]["call"]=="correct" and e["receipt"]["executed"])
    require(motion==prog["physical_steps"]==r["option_ticks"],"Physical time not bound to executed corrections")
    return {**r,"harness":h,"physical":effects,"programs":{"motion_ticks":motion},"dose":None,
            "reward":costed_return(r),"sha256":file_sha256(branch/"result.json"),"source_mismatch":changed,
            "request_id":r["first_proposal_request"]["id"],"handoff_done":r["handoff"]["done"],"file":str(branch/"result.json")}


def s5_sources(physical,study,cases,s5):
    from rua_dualmode.libero.evaluation.serve_lite import lite_identity
    identity=lite_identity(s5)
    original = read(physical.parent/LITE_RECOVERY_NAME/"final/model-freeze.json")["student"]
    require(identity == original["identity"] and s5 == Path(original["checkpoint"]),
            "S5 comparator differs from the frozen baseline release")
    require(identity["adapter_variant"]=="S5" and file_sha256(s5/"adapter_model.safetensors")==identity["adapter_sha256"]
            and file_sha256(s5/"adapter_config.json")==identity["adapter_config_sha256"], "Unfrozen S5 control")
    paths=defaultdict(set)
    by_fork={c["fork_path"]:k for k,c in cases.items()}
    for queue in sorted((physical/"queues").glob("*.json")):
        if any(x in queue.stem.lower() for x in ("sealed","test-","final-")):
            continue
        for row in read(queue):
            args=row["args"]
            k=by_fork.get(str(absolute(row["fork"])))
            if k and "--lite-checkpoint" in args and absolute(flag(args,"--lite-checkpoint"))==s5:
                paths[k].add(physical/"forks"/queue.stem/row["name"]/"A4")
    for file in (study/"services").glob("*/registration.json"):
        reg=read(file);a=reg["args"]
        if a.get("variant")!="Code-C0" or a.get("freeze") or absolute(a["checkpoint"])!=s5:
            continue
        register=absolute(a["enrollment"])
        require(file_sha256(register)==reg["enrollment_sha256"],"S5 assignment changed")
        for row in read(register):
            k=by_fork.get(str(absolute(row["fork"])))
            if k:
                paths[k].add(study/"causal_pairs"/a["name"]/(k[0].replace("/","-")+"-"+str(k[1]))/"A4")
    return paths,identity


def enroll_extra_geometry(study,cases,table,harness):
    # Additional prospective Code batches may provide equal-stack geometry or veto it.
    by_fork={c["fork_path"]:k for k,c in cases.items()}
    for queue in sorted((study/"queues").glob("*.json")):
        if any(w in queue.name.lower() for w in ("test","sealed","final-")):
            continue
        assigned=read(queue)
        if not isinstance(assigned,list):
            continue
        for item in assigned:
            args=item.get("args",[])
            if "--arms" not in args or flag(args,"--arms") != "A3" or "--teacher" not in args:
                continue
            k=by_fork.get(str(absolute(item["fork"])))
            if k is None:
                continue
            variant=flag(args,"--teacher")
            arm=study/"causal_pairs"/queue.stem/item["name"]/"A3"
            file=arm/"result.json"
            if not file.is_file():
                continue
            r=audit_arm(file)
            inv=read(arm.parent/"invocation.json")
            if inv["perception_mode"]!="physical_fusion" or (variant not in TEACHER_FILES and variant not in FIXED_ACTIONS):
                continue
            h,teacher=files_contract(arm,inv,"physical_fusion",variant)
            require(h==harness and r["teacher"]["variant"]==variant and absolute(r["fork"])==absolute(item["fork"]),
                    "Code geometry provenance changed")
            if variant in FIXED_ACTIONS:
                require(r["teacher"]["kind"]=="fixed_jaw_control","Unverified fixed action comparator")
                teacher=verify_fixed_commands(arm,r,variant)
            else:
                require(r["teacher"]["kind"]=="verified_geometry" and
                        r["teacher"]["sha256"]==teacher[TEACHER_FILES[variant][-1]],"Unverified geometric control")
            tag=variant if variant in TEACHERS else "veto:"+variant
            table[k][tag].append({**r,"harness":h,"teacher_source":teacher,"request_id":r["first_proposal_request"]["id"],
                                  "file":str(file),"sha256":file_sha256(file),"dose":None,"handoff_done":r["handoff"]["done"]})


def evaluate(study, physical, checkpoint, s5, library_path=None):
    study,physical,checkpoint,s5=map(absolute,(study,physical,checkpoint,s5))
    cheap_file=physical/"design/fixed-cheap.json"
    prereg=physical/"design/preregistered.json"
    d=design(physical)
    args={"study":str(study),"physical":str(physical),"checkpoint":str(checkpoint),"s5":str(s5),
          "library_path":str(absolute(library_path)) if library_path else None}
    base=dict(schema=VERSION,inputs=args,preregistration_sha256=file_sha256(prereg),code_router_reward=REWARD)
    missing=[str(f) for f in (checkpoint/"code_recovery.json",cheap_file) if not f.is_file()]
    if missing:
        return {**base,"triggered":False,"missing":missing,"positive_originals":[],"negative_states":[]}
    cheap=read(cheap_file)
    verify_cheap_lock(physical,cheap)
    harness,teachers=lock_contract(ROOT,"physical_fusion")
    require(cheap["contract"]==harness and cheap["teachers"]==teachers,"Physical cheap policy not frozen on this interface")
    frozen,lib=frozen_student(checkpoint,Path(args["library_path"]) if library_path else None)
    cases,branches,registers=assignments(study,checkpoint)
    core=[physical/"design"/n for n in ("study-cohort.json","development-panel.json","pre-release-cohort.json","release-curriculum.json",
                      "partial-placement.json","grasp-curriculum.json","discrimination-panel.json")
          if (physical/"design"/n).is_file()]
    pooled=sampled(physical,core)
    for k,c in cases.items():
        if k in pooled:
            require(all(c[f]==pooled[k][f] for f in ("suite","base_task","split")),
                    "Code enrollment conflicts with the original physical cohort")
    registers.update({str(p):file_sha256(p) for p in core})
    code_paths=[*sorted((ROOT/"agent_harness/code_recovery").glob("*.py")),ROOT/"evaluation/code_recovery_fork.py",
                ROOT/"evaluation/code_recovery_policy.py"]
    authority_paths=("evaluation/causal_physical_recovery.py","recovery/physical_admissions.py",
                     "agent_harness/jaw_reset_control.py","recovery/physical_evidence.py")
    authority={p:file_sha256(ROOT/p) for p in authority_paths}
    require(authority=={p:archived_sha256(PHYSICAL_AUTHORITY_REVISION,p) for p in authority_paths},
            "Code G2 physical audit differs from its shared authority revision")
    frozen.update(harness=harness,teacher_sources=teachers,cheap_sha256=file_sha256(cheap_file),
                  physical_authority_revision=PHYSICAL_AUTHORITY_REVISION,
                  physical_authority=authority,formal_interface_sha256=cheap["formal_interface_sha256"],
                  extra_geometry_sources=cheap["extra_geometry_sources"],
                  split_sha256=file_sha256(physical/"design/study-cohort.json"),gate_cohorts_sha256=registers,
                  code_sources={str(p.relative_to(ROOT)):file_sha256(p) for p in code_paths})
    reviews=proof_index(physical)
    for h,refs in proof_index(study).items():
        reviews[h].extend(refs)
    rows,errors,pending=inventory(physical,cases,"physical_fusion",review_map=reviews)
    enroll_extra_geometry(study,cases,rows,harness)
    controls,s5_id=s5_sources(physical,study,cases,s5)
    frozen["s5_sha256"]=s5_id["adapter_sha256"]
    observed,positive,negative,paired=[],[],[],[]
    qualifying_files={}
    requests=set()
    for k,c in cases.items():
        current=rows[k]
        present=[p for p in branches[k] if (p/"result.json").is_file()]
        audited=[student_row(p,c,lib,frozen,reviews) for p in present]
        current["candidate"]=[r for r in audited if not r["source_mismatch"]]
        for s in current["candidate"]:
            require(s["request_id"] not in requests, "Reused proposal across scored Code trajectories")
            requests.add(s["request_id"])
        failed_s5,control_files,other_s5=[],[],[]
        for p in sorted(controls[k]):
            if (p/"result.json").is_file():
                s=audit_arm(p/"result.json")
                inv=read(p.parent/"invocation.json")
                if inv["perception_mode"] != "physical_fusion":
                    other_s5.append({"path":str(p),"perception_mode":inv["perception_mode"]})
                    continue
                h,_=files_contract(p,inv,"physical_fusion","candidate")
                if s["policy"]==s5_id and h==harness and absolute(s["fork"])==Path(c["fork_path"]):
                    failed_s5.append((key(s),not s["success"]))
                    control_files.append(str(p))
        result=eligible_state(current,cheap,d["budget"],frozen)
        observed.append({"instance":k[0],"tick":k[1],"assigned":len(branches[k]),"completed":len(present),
                         "s5_sources":control_files,"other_s5_interfaces":other_s5,
                         "current_execution_contract":len(current["candidate"]),
                         "student_executions":[{"file":s["file"],"sha256":s["sha256"],"official_success":s["success"],
                                                "motion_ticks":s["programs"]["motion_ticks"],
                                                "source_mismatch":s["source_mismatch"],
                                                "reviewed_levels":s["physical"]["reviewed_levels"]} for s in audited],
                         "fixed_action_controls":{t:len(v) for t,v in current.items() if t.startswith("veto:")},
                         "complete_physical_panel":result is not None})
        if not result:
            continue
        primary=result["primary"]
        # All recorded repetitions refer to independent fresh proposals. Missing or duplicate
        # assignments cannot disappear behind a successful rerun.
        require(len({s["request_id"] for s in current["candidate"]})==len(current["candidate"]),"Duplicate student trajectory")
        s5_fails=[failure for comp,failure in failed_s5 if comp==key(primary)]
        if not s5_fails:
            continue
        group={"instance":k[0],"state_hash":c["state_hash"],"original":c["suite"]+"/"+c["base_task"],"split":c["split"]}
        native=audit_arm(Path(result["controls"]["A0"]["file"]))
        paired.append({**group,"fork":c["fork_path"],"tick":k[1],"student_sha256":frozen["adapter_sha256"],
                       "advantage":reward(primary,native)-reward(native,native)})
        all_seen=len(current["candidate"])==len(branches[k])
        if result["positive"] and all_seen and all(s5_fails):
            positive.append(group)
        if result["negative"]:
            negative.append({**group,"negative_type":result["negative_type"]})
        if (result["positive"] and all_seen and all(s5_fails)) or result["negative"]:
            records=[primary,*result["controls"].values(),*result["matched_duration"],*result["student_repeats"]]
            for controls_for_variant in result["extra_geometry"].values():
                records.extend(controls_for_variant)
            for record in records:
                f=Path(record["file"])
                require(record["sha256"] == file_sha256(f), "Changed qualifying result")
                qualifying_files[str(f)]=record["sha256"]
                for interval in record.get("physical",{}).get("intervals",[]):
                    proof=Path(interval["path"])
                    require(file_sha256(proof)==interval["source_file_sha256"], "Changed physical proof")
                    qualifying_files[str(proof)]=interval["source_file_sha256"]
                    for ref in interval.get("semantic_reviews",[]):
                        for name in ("verdict","annotation"):
                            path=Path(ref[name])
                            require(file_sha256(path)==ref[name+"_sha256"],"Changed reviewed source")
                            qualifying_files[str(path)]=ref[name+"_sha256"]
            for path in control_files:
                f=Path(path)/"result.json"
                qualifying_files[str(f)]=file_sha256(f)
    state={"frozen":frozen,"positives":positive,"negative_states":negative,"paired_states":paired,
           "positive_originals":sorted({r["original"] for r in positive})}
    return {**base,**decision(state),"assignments":observed,"physical_inventory_errors":errors,
            "pending_physical_assignments":len(pending),"fixed_cheap":cheap["chosen"],
            "qualifying_file_sha256":qualifying_files}


def validate(receipt):
    g=read(receipt)
    require(g["schema"]==VERSION and g["triggered"],"Code shared RL gate did not pass")
    # Reopen underlying current receipts, cheap calibration, semantic reviews and every repeated student run.
    require(evaluate(**g["inputs"])==g,"Shared Code G2 evidence or registration changed")
    return g


def order_for(gate,receipt):
    shared=Path(gate["inputs"]["physical"])
    token="router-"+gate["frozen"]["adapter_sha256"][:12]
    job={"kind":"router","out":str(shared/"router"/token), "args":["--trigger",str(receipt.resolve())]}
    return {"family":"code","lane":"code-lease","slug":token,"job":job,"trigger_sha256":file_sha256(receipt)}


def require_dispatch(gate, receipt, out):
    order=order_for(gate,receipt)
    shared=Path(gate["inputs"]["physical"])/"router"
    require(read(shared/"dispatch.json")==order and Path(order["job"]["out"])==out.resolve(),
            "Online Code RL requires the single shared coordinator claim")
    start=read(shared/"starts"/(order["slug"]+".json"))
    require(start["pid"]==os.getpid() and start["trigger_sha256"]==order["trigger_sha256"],
            "Current process does not own the verified shared online job")
    return order


def run_on_lease(receipt, permit, url, *, rounds=3, train_per_round=8, dev_per_round=6):
    """Invoked inside the existing lease that serves this checkpoint. No self-allocated second service."""
    from rua_dualmode.libero.benchmark.libero_plus.config import require_prefix
    from rua_dualmode.libero.benchmark.libero_plus.rpc import Transport
    from rua_dualmode.router import online_router_rl as online_router_rl
    from rua_dualmode.router.rl_trigger import reserve_claim, terminal_claim
    from types import SimpleNamespace

    for scope in ("fit","policy","fork","perception"):
        require_permit(permit,scope)
    require_prefix("sim")
    require(min(rounds,train_per_round,dev_per_round)>=1,"Expected positive online updates and deployments")
    gate=validate(receipt)
    shared=Path(gate["inputs"]["physical"])
    order=order_for(gate,receipt)
    folder=shared/"router"
    folder.mkdir(parents=True,exist_ok=True)
    device=os.environ.get("RUA_PLUS_GPU","")
    require(device in {str(i) for i in range(8)}, "Missing shared GPU lease assignment")
    lock_file=(ROOT.parent/"runs/resource_leases"/("gpu-"+device+".lock")).resolve(strict=True)
    from rua_dualmode.libero.tools.code_skill_lane import lease_owner
    held=lease_owner()
    require(held["device"]==device and Path(held["lease"]).resolve()==lock_file,
            "Online worker did not inherit the shared device write lease")
    live=Transport(url)("/version",None,5)
    require(live["identity"]==gate["frozen"]["identity"], "Wrong live OFT/Code service")
    with (folder/".dispatch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if terminal_claim(shared,order):
            return {"status":"terminal","order":order}
        if not reserve_claim(shared,order):
            return {"status":"queued","active":read(folder/"dispatch.json"),"order":order}
    # A second worker can harmlessly re-check gate state while one consumer is already collecting.
    with (folder/(order["slug"]+".lock")).open("a") as worker:
        try:
            fcntl.flock(worker,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {"status":"active","order":order}
        if terminal_claim(shared,order):
            return {"status":"terminal","order":order}
        out=Path(order["job"]["out"])
        require(not out.exists(),"An incomplete online job exists; preserve progress for recovery")
        state={"trigger_sha256":order["trigger_sha256"],"pid":os.getpid(),"service":live,"started_unix":time.time()}
        save(folder/"starts"/(order["slug"]+".json"),state)
        try:
            online_router_rl.run(SimpleNamespace(trigger=receipt,permit=permit,url=url,out=out,rounds=rounds,
                                                train_per_round=train_per_round,dev_per_round=dev_per_round))
        except BaseException as exc:
            state.update(status="failed",error=repr(exc),ended_unix=time.time())
            raise
        else:
            state.update(status="complete",ended_unix=time.time(),updates_sha256=file_sha256(out/"updates.jsonl"))
        finally:
            save(folder/"terminals"/(order["slug"]+".json"),state)
        return state


def write_report(study):
    """Report only artifacts present for this study and its explicitly shared online claim."""
    study=absolute(study)
    out=study/"reports/STATE_FORKING_RL_REPORT.md"
    out.parent.mkdir(parents=True,exist_ok=True)
    with (out.parent/".code-router-report.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _write_report(study,out)


def _write_report(study,out):
    observed=[]
    for f in sorted((study/"rl").glob("*.json"),key=lambda path:(path.stat().st_mtime_ns,path.name)):
        g=read(f)
        if isinstance(g,dict) and g.get("schema")==VERSION and absolute(g["inputs"]["study"])==study:
            observed.append((f,g))
    records=[
        "# 共享 State Forking Router RL", "",
        "每行对应一份不可覆盖的审查快照，按发布时间排列。完成分支和相同执行栈分别按登记分支计数，严格配对按不同快照计数。", "",
        "| Code 策略 | 固定廉价策略 | 已完成 / 已登记 | 相同执行栈 | 严格配对 | 正例原任务 | 负优势状态 | G2 | 在线更新 | 回执 |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---|",
    ]
    released=False
    prerequisites=[]
    for f,g in observed:
        checkpoint=Path(g["inputs"]["checkpoint"])
        ck=checkpoint.parent.name
        updates=0
        if g["triggered"]:
            expected=order_for(g,f)
            shared=Path(g["inputs"]["physical"])/"router"
            finished=shared/"terminals"/(expected["slug"]+".json")
            if finished.is_file():
                terminal=read(finished)
                log=Path(expected["job"]["out"])/"updates.jsonl"
                if terminal.get("status")=="complete" and terminal.get("trigger_sha256")==expected["trigger_sha256"]:
                    require(file_sha256(log)==terminal["updates_sha256"],"Stored online gradient receipt changed")
                    for r in lines(log):
                        folder=Path(r["choice"])
                        choice=read(folder/"choice-before-execution.json")
                        native=audit_arm(folder/"A0/A0/result.json")
                        from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
                        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
                        library=FrozenSkillLibrary.load(Path(g["frozen"]["library"])) if g["frozen"]["library"] else None
                        active=audit_program(folder/"A4/A4",library)[0]
                        require(choice["split"]=="train" and key(native)==key(active) and
                                r["before"]==choice["weights_sha256"] and native["policy"]==active["policy"]==g["frozen"]["identity"]
                                and np.isfinite(r["gradient_step_norm"]),"Unverifiable online update")
                        updates+=int(r["after"]!=r["before"] and r["gradient_step_norm"]>0)
                    released|=updates>0
        status="通过" if g["triggered"] else "未触发"
        link=os.path.relpath(f,out.parent)
        rows=g.get("assignments",[])
        evaluated=f"{sum(x['completed'] for x in rows)} / {sum(x['assigned'] for x in rows)}" if rows else "—"
        same=str(sum(x["current_execution_contract"] for x in rows)) if rows and all("current_execution_contract" in x for x in rows) else "—"
        pairs=len(g["paired_states"]) if "paired_states" in g else "—"
        records.append(f"| {ck} | {g.get('fixed_cheap','—')} | {evaluated} | {same} | {pairs} | {len(g['positive_originals'])} | {len(g['negative_states'])} | {status} | {updates} | [{f.stem}]({link}) |")
        if g.get("missing"):
            prerequisites.append(f"{f.stem} 发布时缺少 " +
                                 "、".join(f"`{Path(p).parent.name}/{Path(p).name}`" for p in g["missing"]) + "。")
    if prerequisites:
        records += ["", *dict.fromkeys(prerequisites)]
    if not observed:
        records+=["","尚无 Code 策略的 G2 审核记录。"]
    records+=["","共享门槛要求一个冻结学生在至少三个原任务提供重复物理救回，覆盖训练组和未参与拟合的开发组，同时观察到同态丢失原生成功，或经语义核验的反向物体效果伴随部署回报下降。每个正例均须有受审的物理进展、相同状态和 OFT 提案、等时保持及重规划、固定几何和 S5 对照，还须在回到 OFT 后达到官方成功。","",
              "共享调度器串行领取通过门槛的策略。在线训练从同一真实快照分别执行被采样策略和反事实策略，在同一冻结服务上计算成对回报并更新 Router。"]
    if not released:
        records+=["","目前可核验的 Code 在线策略梯度更新为 0 次。"]
    pending=out.with_suffix(".tmp")
    pending.write_text("\n".join(records)+"\n")
    pending.replace(out)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rpc-url",help="Dispatch a passing gate on its existing inherited service lease")
    for key in ("study","physical","checkpoint","s5","out","permit"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--library",type=Path)
    a=p.parse_args()
    require_permit(a.permit,"fit")
    out=evaluate(a.study,a.physical,a.checkpoint,a.s5,a.library)
    save(a.out,out)
    write_report(a.study)
    if out["triggered"] and a.rpc_url:
        print(run_on_lease(a.out,a.permit,a.rpc_url))
        write_report(a.study)
    else:
        print("triggered",out["triggered"],"originals",len(out["positive_originals"]))


if __name__=="__main__":
    main()
