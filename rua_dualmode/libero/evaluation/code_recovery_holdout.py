"""Freeze on development, register independent natural/enriched episodes, bind captures and score.

freeze --study CODE --physical PHYSICAL --spec DEV.json
    DEV.json contains enrollment (registered train/dev fork list), controls (fork -> A0..A4
    result files), s5, library, fixed_rules and arms. Each arm maps its label to
    {"checkpoint": "...", "cohort": "..."} for an enrolled development simulation batch.
enroll --study CODE
    Reconstructs the hash-pinned roster from archived B0 metadata and previously published exclusions.
    Pins the Code-owned fallback or an already registered, matching shared operation.
bind --study CODE --population natural|enriched
    After B0 capture, exports the exact fork whitelist, Code/C0 leased-lane argument lists
    and previously registered native/geometry jobs. Preserves interrupted captures.
review --study CODE --population natural|enriched --out REPORT.json
    Reopens actual trajectories and frozen models; never chooses a policy on test.
Run capture/control jobs with scripts.code_holdout_lane --study CODE --population natural|enriched
    --phase capture|controls --permit FILE --gpus N ... --native-ready READY.json [--slug BATCH].
    --plan lists the registration without GPU access. Run enroll, capture, bind, controls, then the
    leased student jobs in execution/<population>/leased-jobs.json and review.
All commands require --permit. Freeze/enrollment artifacts have fixed, write-once paths.
"""
from rua_dualmode.paths import LITE_RECOVERY_NAME

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, fingerprint, policy_identity, require_permit
from rua_dualmode.libero.evaluation.causal_physical_recovery import CHEAP, design, files_contract, key, lock_contract, read, require, save
from rua_dualmode.libero.evaluation.code_holdout_sources import choose, frozen_roster_inputs, reconstruct
from rua_dualmode.libero.evaluation.lite_effects import paired_effect
from rua_dualmode.libero.evaluation.lite_final_design import capture_status, snapshot_valid
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.serve_lite import lite_identity
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery import mine_physical_states as mining
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import start_digest

CODE = ("Code-C1", "Code-C1-Template", "Code-C1-Matched", "Code-C2", "Code-C3", "Fixed-Library")
BASELINES = (*CHEAP, "Code-C0")
LABELS = (*BASELINES, *CODE)
POPULATIONS = ("natural", "enriched")
SIZE = 40
GROUP = 4


def resolved(p):
    return (ROOT / p).resolve()


def slot(label):
    return "Code-C1" if label == "Code-C1-Matched" else label


def case_name(fork):
    return f"{fork.parents[2].name}-{fork.parents[1].name}-{fork.name}"


def freeze_path(study):
    return Path(study).resolve()/"stage2/model-freeze.json"


def require_budget(arm):
    d = read(arm/"design.json")
    require((d["option_steps"], d["program_calls"], d["suffix_steps"], d["replan_steps"]) == (128,16,16,2),
            "Different registered recovery budget")


def control(tag, result_file, frozen, case=None):
    path = Path(result_file).resolve()
    r = audit_arm(path)
    arm = path.parent
    require_budget(arm)
    expected = {"Code-C0":"A4", **{t:"A3" for t in CHEAP[3:]}}.get(tag,tag)
    require(r["arm"]==expected, f"Wrong arm for frozen control {tag}")
    if case is not None:
        bind_result(r, case)
    if tag == "Code-C0" or tag in CHEAP[3:]:
        inv = read(arm.parent/"invocation.json")
        contract, teacher = files_contract(arm, inv, "physical_fusion", tag)
        require(inv["perception_mode"]=="physical_fusion" and contract==frozen["harness"],
                "Different physical control or perception interface")
        if tag == "Code-C0":
            require(r["policy"]==frozen["s5_identity"] and r["teacher"] is None,
                    "Single-call baseline differs from frozen S5")
        else:
            require(teacher==frozen["geometry"][tag] and r["teacher"]["variant"]==tag
                    and r["teacher"]["kind"]=="verified_geometry","Changed geometry comparator")
    if tag != "Code-C0":
        require(r["policy"]==policy_identity("native"), "Control uses a different OFT backbone")
    return r


def same_behavior(a,b):
    # A reporting-only commit may follow the development runs. The behavior files and identity must agree.
    return {k:v for k,v in a.items() if k!="code_revision"} == {k:v for k,v in b.items() if k!="code_revision"}


def verify_fit(ck,cfg,train,pin):
    meta=read(pin(ck/"code_recovery.json"))
    records=[json.loads(s) for s in pin(ck.parent/"fit.jsonl").read_text().splitlines()]
    eligible={(r["state_id"],r["turn"],r["sample_kind"]) for r in train}
    require(meta["steps"]==cfg["steps"]==len(records)>0 and any(r["grad"]>0 for r in records)
            and all(r["step"]==i and np.isfinite(r["nll"]) and np.isfinite(r["grad"]) and
                    (r["state_id"],r["turn"],r["sample_kind"]) in eligible for i,r in enumerate(records,1)),
            "Fit/gradient log differs from the training contract")
    receipt=pin(ck.parent/"retention.json")
    rows=read(receipt)
    require(file_sha256(receipt)==meta["retention_sha256"] and len(rows)==16
            and len({r["input"] for r in rows})==8,"Incomplete ACT retention inputs")
    with np.load(pin(ck.parent/"fixed-actions.npz"),allow_pickle=False) as arrays:
        for i,r in enumerate(rows):
            field=("normalized","osc_pose")[i%2]
            a,b=(arrays[f"{i//2}_{field}_{s}"] for s in ("before","disabled"))
            require(r["output"]==field and np.isfinite(a).all() and a.shape==b.shape==(8,7)
                    and r["equal"] and r["max_abs_diff"]==0 and np.array_equal(a,b),"ACT retention changed")


def publish(study,physical,spec_path):
    from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
    from rua_dualmode.libero.evaluation.code_recovery_fork import arm_contract
    from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
    from rua_dualmode.libero.evaluation.serve_code_recovery import code_identity
    from rua_dualmode.libero.evaluation.code_fixed_library import validate_rules
    from rua_dualmode.training.code_recovery_dataset import load_release

    study, physical, spec_path = map(resolved, (study, physical, spec_path))
    output = freeze_path(study)
    require(not (output.parent/"opening.json").exists(), "Independent roster was already opened")
    spec=read(spec_path)
    require(set(spec["arms"])==set(CODE), "Freeze all preregistered code ablations")
    ds=design(physical)
    files = {}
    def pin(path):
        p=resolved(path)
        files[str(p)]=file_sha256(p)
        return p
    enrollment=pin(spec["enrollment"])
    controls=read(pin(spec["controls"]))
    pin(spec_path)
    protocol=read(pin(study/"receipts/student-protocol-01.json"))
    require(protocol["cohort_sha256"]==file_sha256(enrollment),"Development enrollment did not precede selection")
    dev=[]
    for case in read(enrollment):
        fork=resolved(case["fork"])
        meta=read(pin(fork/"fork.json"))
        part=meta["context"]["split"]
        info=meta["context"]["spec"]
        require(part in {"train","dev"} and part==split_for(info["suite"],info["original_task"]),
                "Development enrollment contains an independent-test group")
        if part=="dev":
            dev.append(fork)
    require(dev and len(dev)==len(set(dev)),"No independent development assignments or duplicate assignment")
    lib=FrozenSkillLibrary.load(pin(spec["library"]))
    rules=read(pin(spec["fixed_rules"]))
    validate_rules(rules,lib)
    s5=resolved(spec["s5"])
    s5_id=lite_identity(s5)
    require(s5_id==read(pin(physical.parent/LITE_RECOVERY_NAME/"final/model-freeze.json"))["student"]["identity"],
            "Code-C0 differs from canonical frozen S5")
    for name,k in (("adapter_model.safetensors","adapter_sha256"),("adapter_config.json","adapter_config_sha256")):
        require(file_sha256(pin(s5/name))==s5_id[k],"S5 checksum mismatch")
    harness, geometry=lock_contract(ROOT,"physical_fusion")
    formal_file=physical/"design/formal-fusion-contract.json"
    if formal_file.is_file():
        formal=read(pin(formal_file))
        require(harness==formal["harness"] and geometry==formal["ranked_geometry"],"Formal physical contract changed")
    # RQ1--3 compare each prespecified cheap control. The shared online G2
    # separately retains its original fixed-cheap training calibration.
    b0=spec.get("b0_index") or read(resolved(spec["arms"]["Code-C1"]["checkpoint"]).parent/"config.json")["b0_index"]
    roster_inputs=frozen_roster_inputs(physical,resolved(b0))

    frozen=dict(version="code-holdout-v2",roster_inputs=roster_inputs,study=str(study),physical=str(physical),s5=str(s5),s5_identity=s5_id,
                enriched_landmark_rule="First original ranked proposal with at least one available physical step before the common native suffix; retain episodes without an eligible proposal.",
                harness=harness,geometry=geometry,budget=ds["budget"],arm_contracts={},deployments={},
                sealed_roster_sha256=ds["test_roster_sha256"],preregistered_sha256=file_sha256(pin(physical/"design/preregistered.json")),
                library=str(resolved(spec["library"])),fixed_rules=str(resolved(spec["fixed_rules"])))
    groups=set()
    for path in read(Path(frozen["library"]))["arms"]:
        row=read(pin(Path(path)/"result.json"))
        require(row["split"] in {"train","dev"} and split_for(row["suite"],row["original_task"])==row["split"],
                "Skill library depends on independent tests")
        groups.add(row["suite"]+"/"+row["original_task"])
    candidates=defaultdict(dict)
    native_reference={}
    for label in CODE:
        info=spec["arms"][label]
        ck,cohort=resolved(info["checkpoint"]),resolved(info["cohort"])
        requires_lib=label in {"Code-C3","Fixed-Library"}
        active_lib=lib if requires_lib else None
        identity=code_identity(ck,active_lib)
        variant=slot(label)
        require(identity["adapter_variant"]==("Code-C3" if label=="Fixed-Library" else variant),"Wrong Code adapter")
        ctx=arm_contract(variant,identity,Path(frozen["library"]) if active_lib else None,
                         Path(frozen["fixed_rules"]) if label=="Fixed-Library" else None)
        cfg=read(pin(ck.parent/"config.json"))
        pin(ck/"code_recovery.json")
        data=resolved(cfg["data"])
        require(cfg["variant"]==identity["adapter_variant"] and bool(cfg["template_matched"])==(label=="Code-C1-Matched")
                and cfg["manifest_sha256"]==file_sha256(pin(data/"manifest.json")), "Learning-data identity mismatch")
        tr,validation,counts=load_release(data,cfg["variant"],active_lib,template_matched=cfg["template_matched"])
        require(counts==cfg["counts"],"SFT release changed since training")
        verify_fit(ck,cfg,tr,pin)
        groups.update(r["suite"]+"/"+r["original_task"] for r in tr+validation)
        for name in ("adapter_model.safetensors","adapter_config.json"):
            pin(ck/name)
        frozen["deployments"][label]={"checkpoint":str(ck),"library":frozen["library"] if active_lib else None,
                                      "rules":frozen["fixed_rules"] if label=="Fixed-Library" else None}
        frozen["arm_contracts"][label]=ctx
        require(cohort.parent==(study/"causal_pairs"), "Development arm is not from this study")
        reg=read(pin(study/"services"/cohort.name/"registration.json"))
        require(reg["enrollment_sha256"]==file_sha256(enrollment) and not reg["args"].get("freeze"),
                "Development cohort does not match preregistration")
        from rua_dualmode.libero.evaluation.code_recovery_retries import TechnicalAssignments
        parent_registration=study/"services"/cohort.name/"registration.json"
        lineage=TechnicalAssignments(study,parent_registration)
        files.update(lineage.bindings)
        for fork in dev:
            arm=lineage.selected(fork)
            file=arm/"result.json"
            if not file.exists():
                stop=arm/"interrupted.json"
                technical=lineage.evidence(fork)
                if stop.exists():
                    pin(stop)
                elif technical and technical["status"]=="interrupted":
                    pin(Path(technical["registration"]).parent/"evaluation.json")
                else:
                    raise ValueError("Development run still lacks a terminal outcome or interruption")
                continue
            result,ev=audit_program(arm,active_lib)
            require_budget(arm)
            inv=read(pin(arm.parent/"invocation.json"))
            require(same_behavior(inv,ctx) and result["split"]=="dev" and resolved(result["fork"])==fork
                    and result["policy"]==identity and ev["variant"]==variant, "Changed development deployment")
            pin(file)
            groups.add(result["suite"]+"/"+result["original_task"])
            candidates[str(fork)][label]=result
    common=[]
    for fork in dev:
        k=str(fork)
        ctr={}
        for a,label in (("A0","A0"),("A1","A1"),("A2","A2"),("A3","physical_t1"),("A4","Code-C0")):
            path=controls.get(k,{}).get(a)
            if path:
                r=control(label,pin(path),frozen)
                require(r["split"]=="dev" and resolved(r["fork"])==fork,"Development control from another fork")
                ctr[label]=r
        cand=candidates[k]
        if len(ctr)==5 and set(cand)==set(CODE):
            require(len({key(r) for r in [*ctr.values(),*cand.values()]})==1,"Unmatched development states")
            common.append(k)
            native_reference[k]=ctr["A0"]["success"]
    require(common,"No completed common development fork for all frozen arms and controls")
    scores={l:{"official_successes":sum(candidates[k][l]["success"] for k in common),
               "wall_s":sum(candidates[k][l]["wall_s"] for k in common)} for l in CODE}
    selected=min(("Code-C1","Code-C2","Code-C3"), key=lambda l:(-scores[l]["official_successes"],scores[l]["wall_s"],l))
    from rua_dualmode.libero.evaluation.lite_effects import planning
    from scipy.stats import beta
    changes=sum(candidates[k][selected]["success"]!=native_reference[k] for k in common)
    n=len(common)
    rate=changes/n
    upper=float(beta.ppf(.975,changes+1,n-changes)) if changes<n else 1.
    power={"valid_pairs":n,"discordant":changes,"measured_discordance":rate,"target_gain":.05,
           "required_pairs_estimate":planning(rate,.05) if rate>=.05 else None,
           "upper95_discordance":upper,"required_pairs_at_upper95":planning(upper,.05) if upper>=.05 else None,
           "fixed_enrolled_per_population":SIZE}
    require(frozen["deployments"]["Fixed-Library"]["checkpoint"] == frozen["deployments"]["Code-C3"]["checkpoint"],
            "Fixed Library must use the exact C3 model and validated functions")
    for rel in ("evaluation/code_recovery_holdout.py","evaluation/code_holdout_sources.py","scripts/code_holdout_lane.py",
                "evaluation/code_recovery_pairs.py","evaluation/lite_pairs.py","evaluation/lite_batch.py",
                "evaluation/eval_libero_plus_native.py","scripts/code_recovery_lane.py","scripts/code_skill_lane.py",
                "evaluation/lite_fork.py","evaluation/lite_final_design.py","recovery/mine_physical_states.py",
                "benchmark/libero_plus/rpc.py","state_forking/libero_plus.py","state_forking/lite.py"):
        pin(ROOT/rel)
    frozen.update(selected=selected,selection_rule="highest common development official successes, then lower wall time, then label",
                  development={"common_forks":common,"enrolled":len(dev),"scores":scores,"power":power},exposed_originals=sorted(groups),files=files)
    save(output,frozen)
    return output


def check(study, *, verify_files=True):
    f=freeze_path(study)
    frozen=read(f)
    require(frozen["version"]=="code-holdout-v2" and freeze_path(frozen["study"])==f
            and set(frozen["arm_contracts"])==set(CODE),"Unrecognized or relocated holdout freeze")
    if verify_files:
        require(all(file_sha256(Path(p))==sha for p,sha in frozen["files"].items()),"Frozen evidence or code changed")
    return frozen


def landmark(pop,row,*,suffix_steps=16):
    if pop=="natural":
        tick=(32,64,96)[int(mining.rank("natural-boundary",row["instance"])[:8],16)%3]
        return {"tick":tick,"stage":"recovery_boundary"}
    r=read(Path(row["directory"])/"result.json")
    require(r["baseline"]=="B0" and r["instance"]==row["instance"] and not r["success"] and r["reason"]=="tick_budget",
            "Failure-enriched row does not match original B0")
    spans=mining.landmarks({**row,"ticks":r["ticks"]})
    # A late, high-ranked contact can leave no room before the reserved
    # native suffix. Keep the episode and the original proposal ordering.
    return next((span for span in spans if r["ticks"]-span["tick"]>suffix_steps),
                {"tick":None,"stage":None})


def enroll(study):
    frozen=check(study)
    root=freeze_path(study).parent
    physical=Path(frozen["physical"])
    sealed=reconstruct(frozen,root)
    save(root/"opening.json",{"freeze_sha256":file_sha256(freeze_path(study)),
                              "roster_sha256":frozen["sealed_roster_sha256"],
                              "own_roster_file_sha256":file_sha256(root/"roster.json")})
    used=set()
    output={}
    requests=[]
    for pop in POPULATIONS:
        rows=sealed[pop]
        require(len(rows)==SIZE,"Wrong preregistered population size")
        panel=[]
        for i,r in enumerate(rows):
            group=r["suite"]+"/"+r["base_task"]
            require(r["instance"].startswith(r["suite"]+"/") and r["instance"] not in used and r["split"]==split_for(r["suite"],r["base_task"])=="test"
                    and group not in frozen["exposed_originals"],"Duplicated episode or original-task leakage")
            used.add(r["instance"])
            b=landmark(pop,r,suffix_steps=frozen["budget"]["suffix_steps"])
            slug=f"test-v2-{pop}-capture-{i//GROUP:02d}"
            capture=physical/"final/capture"/slug/r["instance"]
            fork=capture/"live-forks"/str(b["tick"]) if b["tick"] is not None else None
            panel.append({**r,"tick":b["tick"],"boundary":b,"batch":i//GROUP,"capture_path":str(capture),
                          "fork_path":str(fork) if fork else None,"reset_fork_path":str(capture/"live-forks/0")})
        output[pop]=panel
        for offset in range(0,len(panel),GROUP):
            subset=panel[offset:offset+GROUP]
            slug=f"test-v2-{pop}-capture-{offset//GROUP:02d}"
            marks={}
            for case in subset:
                boundary=case["tick"]
                anchors={}
                if boundary is not None:
                    for tick in (boundary-24,boundary-8):
                        if tick>=0:
                            anchors[tick]={"tick":tick,"stage":"early_execution" if tick else "reset"}
                    anchors[boundary]={"tick":boundary,"stage":case["boundary"]["stage"]}
                if pop=="natural":
                    anchors[0]={"tick":0,"stage":"reset"}
                marks[case["instance"]]=[anchors[t] for t in sorted(anchors)]
            artifact=root/"boundaries"/(slug+".json")
            save(artifact,marks)
            nominal={"kind":"eval","slug":slug,"out":str(physical/"final/capture"/slug),
                     "lane_role":"native","args":["--baseline","B0","--setting","adapted","--split","test",
                         "--exact-glass","--parallel-environments","3","--archive-boundaries",str(artifact),"--instances",
                         *[c["instance"] for c in subset]]}
            allocation=choose(root.parent,physical,frozen,pop,subset,nominal)
            requests.append({**nominal,"owner":allocation["owner"],"out":allocation["out"],"population":pop})
            for case in subset:
                cap=Path(allocation["out"])/case["instance"]
                fork=cap/"live-forks"
                case.update(owner=allocation["owner"],capture_path=str(cap),capture_job=slug,
                            fork_path=str(fork/str(case["tick"])) if case["tick"] is not None else None,
                            reset_fork_path=str(fork/"0"))
    save(root/"shared-capture-jobs.json",requests)
    f=root/"enrollment.json"
    save(f,{"freeze_sha256":file_sha256(freeze_path(study)),"opening_sha256":file_sha256(root/"opening.json"),
            "panels":output})
    return f


def registered(study,pop):
    root=freeze_path(study).parent
    opened=read(root/"opening.json")
    roll=read(root/"enrollment.json")
    f=check(study,verify_files=False)
    require(roll["freeze_sha256"]==opened["freeze_sha256"]==file_sha256(freeze_path(study))
            and opened["roster_sha256"]==f["sealed_roster_sha256"]
            and roll["opening_sha256"]==file_sha256(root/"opening.json"),"Enrollment does not belong to this freeze")
    # Recompute the deterministic enrollment. Immutable save rejects any tampered selection.
    enroll(study)
    return roll["panels"][pop]


def capture_terminal(row,study):
    if row["tick"] is None:
        return {"landmark":"no_eligible_boundary","prefix_wall_s":None}
    stat=capture_status(row)
    if stat["landmark"] not in ("missing","invalid_capture"):
        stage=study/"stage2"
        spec=read(stage/"source-locks"/(row["capture_job"]+".json"))["expected"]
        capture=Path(row["capture_path"])
        manifest=read(capture.parents[1]/"manifest.json")
        boundary_file=Path(spec["args"][spec["args"].index("--archive-boundaries")+1])
        boundaries={case:{b["tick"]:b["stage"] for b in items} for case,items in read(boundary_file).items()}
        require(manifest["baseline"]=="B0" and manifest["setting"]=="adapted" and manifest["split"]=="test"
                and manifest["policy"]==policy_identity("native") and set(manifest["instances"])==set(boundaries)
                and manifest["glass_implementation"]=="pinned-glass-identical-rng-v1"
                and manifest["live_boundary_manifest"]==fingerprint(boundaries),"Capture used a different frozen B0 population or boundary")
        if stat["landmark"]=="reached":
            from rua_dualmode.router.array_digest import digest
            main=Path(row["fork_path"])
            executed=np.load(main/"actions_before_boundary.npy",mmap_mode="r",allow_pickle=False)
            ticks=boundaries[row["instance"]]
            for t,stage_name in ticks.items():
                anchor=main.parent/str(t)
                require(snapshot_valid(anchor,row,t),"Archived camera history is missing one of its registered anchors")
                meta=read(anchor/"fork.json")
                require(digest(executed[:t])==meta["causal_history_sha256"] and meta["context"]["stage"]==stage_name,
                        "Executed native history or stage differs from the enrolled boundary")
        return stat
    stop=Path(row["capture_path"])/"interrupted.json"
    if stop.is_file():
        return {**stat,"interruption_file":str(stop),"interruption_sha256":file_sha256(stop)}
    if row["owner"]=="code":
        terminal=study/"stage2/operations"/row["capture_job"]/"terminal.json"
        if terminal.is_file():
            t=read(terminal)
            require(t["status"] in {"failed","complete"} and t["out"]==str(Path(row["capture_path"]).parents[1]),
                    "Incorrect local capture terminal")
            return {**stat,"interruption_file":str(terminal),"interruption_sha256":file_sha256(terminal)}
    else:
        # Read exported capture evidence only. A foreign worker queue is never a scoring source.
        failed=Path(row["capture_path"]).parents[1]/"interrupted.json"
        if failed.is_file():
            return {**stat,"interruption_file":str(failed),"interruption_sha256":file_sha256(failed)}

    require(False,"A registered B0 capture is still outstanding")


def bind(study,pop):
    frozen=check(study)
    root=freeze_path(study).parent
    rows=registered(study,pop)
    physical=Path(frozen["physical"])
    selected=[]
    whitelist=[]
    for r in rows:
        stat=capture_terminal(r,root.parent)
        bound=dict(case=r,status=stat)
        if stat["landmark"]=="reached":
            fork=Path(r["fork_path"])
            sha=(fork/"fork.sha256").read_text()
            require(snapshot_valid(fork,r,r["tick"]),"Capture no longer matches preregistered test case")
            bound.update(fork_sha256=sha,state_hash=start_digest(read(fork/"fork.json")))
            whitelist.append(sha)
        if stat["landmark"] in ("reached","terminal_before_landmark"):
            bound["capture_sha256"]=file_sha256(Path(r["capture_path"])/"result.json")
        selected.append(bound)
    base=root/"execution"/pop
    manifest=base/"cases.json"
    save(manifest,{"enrollment_sha256":file_sha256(root/"enrollment.json"),"cases":selected})
    reached=[{"fork":x["case"]["fork_path"]} for x in selected if x.get("fork_sha256")]
    save(base/"reached.json",reached)
    for label in CODE:
        save(base/(label+".json"),{"label":label,"population":pop,"study":str(resolved(study)),
             "freeze_sha256":file_sha256(freeze_path(study)),"cases_sha256":file_sha256(manifest),
             "arm_contracts":{slot(label):frozen["arm_contracts"][label]},"forks":whitelist})
    save(base/"Code-C0.json",{"label":"Code-C0","population":pop,"study":str(resolved(study)),
         "freeze_sha256":file_sha256(freeze_path(study)),"cases_sha256":file_sha256(manifest),
         "s5_identity":frozen["s5_identity"],"forks":whitelist})
    jobs=[]
    for label in ("Code-C0",*CODE):
        deploy=frozen["deployments"].get(label,{"checkpoint":frozen["s5"],"library":None,"rules":None})
        name=f"test-code-{pop}-{label}"
        reference=base/(label+".json")
        args=["--study",str(resolved(study)),"--name",name,"--variant","Code-C3" if label=="Fixed-Library" else slot(label),
              "--enrollment",str(base/"reached.json"),"--checkpoint",deploy["checkpoint"],"--freeze",str(reference)]
        if deploy["library"]:
            args+=["--library",deploy["library"]]
        if deploy["rules"]:
            args+=["--fixed-rules",deploy["rules"]]
        jobs.append({"module":"scripts.code_recovery_lane","args":args,"assigned":len(reached)})
    save(base/"leased-jobs.json",jobs)
    controls=[]
    for offset in range(0,len(rows),GROUP):
        group=[x for x in selected[offset:offset+GROUP] if x.get("fork_sha256")]
        if not group:
            continue
        for role,opts in [("controls",["--arms","A0","A1","A2"]),
                          *((t,["--arms","A3","--teacher",t]) for t in CHEAP[3:])]:
            slug=f"test-v2-{pop}-{role}-{offset//GROUP:02d}"
            options=opts+["--perception-mode","physical_fusion","--option-steps","128","--program-calls","16",
                         "--suffix-steps","16","--replan-steps","2"]
            nominal={"kind":"lite_batch","lane_role":"native","slug":slug,"out":str(physical/"forks"/slug),
                     "cases":[{"fork":x["case"]["fork_path"],"name":case_name(Path(x["case"]["fork_path"])),
                               "args":options} for x in group]}
            alloc=choose(root.parent,physical,frozen,pop,[x["case"] for x in group],nominal)
            controls.append({**nominal,"owner":alloc["owner"],"out":alloc["out"],"population":pop})

    save(base/"shared-control-jobs.json",controls)
    return manifest


def authorize(lockpath,variant,provenance,fork):
    """Verify a single execution against the post-freeze canonical enrollment and actual fork."""
    path=Path(lockpath).resolve()
    lock=read(path)
    study=Path(lock["study"])
    pop,label=lock["population"],lock["label"]
    root=freeze_path(study).parent
    require(pop in POPULATIONS and label in CODE and slot(label)==variant
            and path==root/"execution"/pop/(label+".json"),"Not a registered held-out execution file")
    frozen=check(study,verify_files=False)
    roll=read(root/"enrollment.json")
    opened=read(root/"opening.json")
    cases_path=path.with_name("cases.json")
    cases=read(cases_path)
    require(lock["freeze_sha256"]==opened["freeze_sha256"]==roll["freeze_sha256"]==file_sha256(freeze_path(study))
            and opened["roster_sha256"]==frozen["sealed_roster_sha256"]
            and file_sha256(root/"opening.json")==roll["opening_sha256"]
            and cases["enrollment_sha256"]==file_sha256(root/"enrollment.json")
            and file_sha256(cases_path)==lock["cases_sha256"] and lock["arm_contracts"]=={variant:provenance}
            and frozen["arm_contracts"][label]==provenance,"Changed split, selection rule, model or execution code")
    same=[c for c in cases["cases"] if c["case"]["fork_path"] and Path(c["case"]["fork_path"]).resolve()==Path(fork).resolve()]
    require(len(same)==1 and same[0]["case"] in roll["panels"][pop],"Fork not enrolled")
    item=same[0]
    require(item["status"]["landmark"]=="reached" and snapshot_valid(fork,item["case"],item["case"]["tick"]),
            "No verified snapshot was captured for this independent case")
    sha=(Path(fork)/"fork.sha256").read_text()
    require(sha==item["fork_sha256"] and sha in lock["forks"],"Different independent-test snapshot")


def bind_result(r,c):
    require(r["instance"]==c["instance"] and r["suite"]==c["suite"] and r["original_task"]==c["base_task"]
            and r["split"]=="test" and r["tick"]==c["tick"] and resolved(r["fork"])==resolved(c["fork_path"]),
            "Wrong independent original, boundary or start")


def primary_arm(study,pop,case,label):
    name=case_name(Path(case["fork_path"]))
    if label in CODE or label=="Code-C0":
        return study/"causal_pairs"/f"test-code-{pop}-{label}"/name/"A4"
    arm=label if label in ("A0","A1","A2") else "A3"
    group="controls" if arm in ("A0","A1","A2") else label
    slug=f"test-v2-{pop}-{group}-{case['batch']:02d}"
    lock=read(study/"stage2/source-locks"/(slug+".json"))
    return Path(lock["out"])/name/arm


def technical_retry(study,pop,case,label,*,register=False):
    from rua_dualmode.libero.evaluation.lite_final_retry import technical_evidence
    from rua_dualmode.libero.state_forking.lite import design as fork_design
    fork=Path(case["fork_path"])
    primary=primary_arm(study,pop,case,label)
    directory=study/"stage2/retries"/pop/label/case_name(fork)
    receipt=directory/"registration.json"
    if not register and not receipt.is_file():
        return None
    expected=fork_design(read(fork/"fork.json"),policy_identity("native"),option_steps=128,
                         program_calls=16,suffix_steps=16,replan_steps=2)
    status,proof=technical_evidence(primary,primary.name,case["instance"],case["tick"],expected)
    if status!="eligible":
        require(not receipt.exists(),"Registered technical parent is no longer eligible")
        return None
    dest=directory/"run"/primary.name
    record={"primary":str(primary),"retry":str(dest),"fork":str(fork),"label":label,"population":pop,
            "freeze_sha256":file_sha256(freeze_path(study)),"interruption":proof}
    if register:
        save(receipt,record)
    require(read(receipt)==record,"Technical retry contract changed")
    return dest


def arm_paths(study,physical,pop,case,label):
    primary=primary_arm(study,pop,case,label)
    retry=technical_retry(study,pop,case,label)
    return [primary,retry] if retry else [primary]


def assigned_result(paths,case):
    good=[p/"result.json" for p in paths if (p/"result.json").is_file()]
    require(len(good)<=1,"Repeated scored treatment in independent test")
    stops=[]
    for arm in paths:
        interrupted=arm/"interrupted.json"
        if interrupted.is_file():
            rec=read(interrupted)
            require(rec["arm"]==arm.name and rec["instance"]==case["instance"] and rec["tick"]==case["tick"],
                    "Wrong interruption record")
            stops.append(str(interrupted))
    if good and good[0].parent!=paths[0]:
        from rua_dualmode.libero.evaluation.lite_final_retry import technical_evidence
        from rua_dualmode.libero.state_forking.lite import design as fork_design
        expected=fork_design(read(Path(case["fork_path"])/"fork.json"),policy_identity("native"),
                             option_steps=128,program_calls=16,suffix_steps=16,replan_steps=2)
        status,proof=technical_evidence(paths[0],paths[0].name,case["instance"],case["tick"],expected)
        receipt=read(good[0].parents[2]/"registration.json")
        require(status=="eligible" and receipt["interruption"]==proof and receipt["primary"]==str(paths[0])
                and receipt["retry"]==str(good[0].parent),"Supplemental result lacks its registered technical parent")
    return (good[0] if good else None),stops


def summarize(states,selected):
    complete=[r for r in states if set(r["outcomes"])==set(LABELS)]
    def effect(left,right):
        pairs=[(r["outcomes"][left],r["outcomes"][right],r) for r in complete]
        return paired_effect(pairs,len(states))
    def latency(left,right):
        deltas=[r["wall_s"][left]-r["wall_s"][right] for r in complete if
                r["wall_s"].get(left) is not None and r["wall_s"].get(right) is not None]
        return {"latency_n":len(deltas),"median_extra_end_to_end_s":median(deltas) if deltas else None}
    comparison=[(selected,k) for k in BASELINES]+[("Code-C1","Code-C0"),("Code-C2","Code-C1"),
            ("Code-C3","Code-C2"),("Code-C3","Fixed-Library"),("Code-C1-Matched","Code-C1-Template")]
    return {"enrolled":len(states),"complete":len(complete),"missing":len(states)-len(complete),
            "prefix_terminal":sum(r["capture_status"]=="terminal_before_landmark" for r in states),
            "contrasts":{f"{a} vs {b}":{**effect(a,b),**latency(a,b)} for a,b in dict.fromkeys(comparison)},
            "exclusive_terminal_candidates":[r["instance"] for r in complete if not r["shared_prefix"] and
                  r["outcomes"][selected] and not any(r["outcomes"][t] for t in BASELINES)
                  and r["programs"][selected]["physical_steps"]>0 and r["programs"][selected]["suffix_ticks"]>0]}


def review(study,pop,out):
    from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
    from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
    study=resolved(study)
    frozen=check(study)
    physical=Path(frozen["physical"])
    base=freeze_path(study).parent/"execution"/pop
    # Verify current captures and re-derive the whitelist. Changes invalidate the release.
    cases_file=bind(study,pop)
    states=[]
    lib=FrozenSkillLibrary.load(Path(frozen["library"]))
    for assigned in read(cases_file)["cases"]:
        c,s=assigned["case"],assigned["status"]
        entry={"instance":c["instance"],"original":c["base_task"],"suite":c["suite"],"tick":c["tick"],
               "capture_status":s["landmark"],"shared_prefix":False,"outcomes":{},"wall_s":{},"programs":{},
               "source":{},"missing":[],"interruptions":[]}
        states.append(entry)
        if s["landmark"]=="terminal_before_landmark" and pop=="natural":
            entry.update(shared_prefix=True,outcomes={k:s["shared_prefix_success"] for k in LABELS},
                         wall_s={k:s["prefix_wall_s"] for k in LABELS},source={"B0":c["capture_path"]})
            continue
        if s["landmark"]!="reached":
            entry["missing"]=list(LABELS)
            if s.get("interruption_file"):
                entry["interruptions"].append(s["interruption_file"])
            continue
        observed=[]
        for label in LABELS:
            paths=arm_paths(study,physical,pop,c,label)
            file,stops=assigned_result(paths,c)
            entry["interruptions"].extend(stops)
            if not file:
                entry["missing"].append(label)
                for path in paths:
                    if path.is_relative_to(study/"stage2/owned/controls"):
                        terminal=study/"stage2/operations"/path.parents[1].name/"terminal.json"
                        if terminal.is_file() and read(terminal)["status"]=="failed":
                            entry["interruptions"].append(str(terminal))
                continue
            if label in CODE:
                inv=read(file.parents[1]/"invocation.json")
                authorize(base/(label+".json"),slot(label),inv,Path(c["fork_path"]))
                r,evidence=audit_program(file.parent,lib if label in {"Code-C3","Fixed-Library"} else None)
                require_budget(file.parent)
                require(r["policy"]==frozen["arm_contracts"][label]["policy"] and evidence["variant"]==slot(label),
                        "Wrong independently deployed arm")
                bind_result(r,c)
                entry["programs"][label]=evidence
            else:
                r=control(label,file,frozen,c)
            require(r["state_hash"]==assigned["state_hash"],"Arm restored another physical start")
            observed.append(key(r))
            entry["outcomes"][label]=r["official_final_success"]
            prefix=s["prefix_wall_s"]
            entry["wall_s"][label]=prefix+r["wall_s"] if prefix is not None else None
            entry["source"][label]={"result":str(file),"sha256":file_sha256(file)}
        require(len(set(observed))<=1,"Arms differ in physical start, native proposal or time budget")
    report={"population":pop,"selected_before_opening":frozen["selected"],"freeze_sha256":file_sha256(freeze_path(study)),
            "cases_sha256":file_sha256(cases_file),"scoring":"forced intervention; all-registered, complete-case joint panel",
            "summary":summarize(states,frozen["selected"]),"states":states}
    save(Path(out),report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    sub=p.add_subparsers(dest="action",required=True)
    for cmd in ("freeze","enroll","bind","review"):
        item=sub.add_parser(cmd)
        item.add_argument("--study",type=Path,required=True)
        item.add_argument("--permit",type=Path,required=True)
        if cmd=="freeze":
            item.add_argument("--physical",type=Path,required=True)
            item.add_argument("--spec",type=Path,required=True)
        if cmd in ("bind","review"):
            item.add_argument("--population",choices=POPULATIONS,required=True)
        if cmd=="review":
            item.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    require_permit(a.permit,"evaluate")
    if a.action=="freeze":
        print(publish(a.study,a.physical,a.spec))
    elif a.action=="enroll":
        print(enroll(a.study))
    elif a.action=="bind":
        print(bind(a.study,a.population))
    else:
        print(json.dumps(review(a.study,a.population,a.out)["summary"],indent=2))


if __name__=="__main__":
    main()
