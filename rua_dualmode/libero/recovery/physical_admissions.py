"""Export evidence-bound S6–S8 demonstrations and every registered train/dev teacher attempt."""
from rua_dualmode.paths import RUA_ROOT
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import os
import subprocess
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.lite_units import decode_program
from rua_dualmode.libero.agent_harness.lite_wire import row_chat
from rua_dualmode.libero.agent_harness.physical_wire import PHYSICAL_VARIANTS
from rua_dualmode.libero.agent_harness.physical_pixel_wire import validation, supervision, decode_for
from rua_dualmode.libero.recovery.physical_evidence import load_record, sensor_frames
from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, require_permit
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.physical_semantic_review import judge
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery.object_progress import CAMERAS
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.training.lite_admissions import audit_session, key as match_key


LEVELS=("L2","L3","L4")
ARMS={"A0","A1","A2","A3","TA"}


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def emit(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")


def emit_lines(path, records):
    with path.open("x") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False)+"\n")


def require(condition, text):
    if not condition:
        raise ValueError(text)


def local(root, rel):
    p=(root/rel).resolve()
    require(p.is_relative_to(root.resolve()) and p.is_file(), f"Missing or unbound source file {p}")
    return p


def cohort(study, extra):
    pool={}
    inputs=[study/"design/study-cohort.json", *extra]
    for name in ("pre-release-cohort.json","release-curriculum.json","grasp-subset.json","partial-placement.json"):
        source=study/"design"/name
        if source.is_file() and source.resolve() not in {p.resolve() for p in inputs}:
            inputs.append(source)
    for p in inputs:
        for row in load(p)["selected"]:
            require(row["split"] in ("train","dev") and split_for(row["suite"],row["base_task"])==row["split"],
                    f"Invalid original-task cohort {p}")
            stages={int(b["tick"]):b["stage"] for b in row.get("boundaries",[])}
            info={"suite":row["suite"],"original_task":row["base_task"],"split":row["split"],"category":row["category"],
                  "difficulty":row.get("difficulty"),"stages":stages}
            old=pool.setdefault(row["instance"],info)
            require(all(old[k]==info[k] for k in ("suite","original_task","split","category")),
                    "A cohort reassigned an original task")
            # A second capture design may give the same landmark a different hypothesis.
            # The authoritative physical stage for completed arms comes from their fork.
            for tick,stage in stages.items():
                old["stages"].setdefault(tick,stage)
    return pool,{str(p.resolve()):file_sha256(p) for p in inputs}


def inventory(study, pool, batches):
    queue_dir=study/"queues"
    queue_files=sorted(queue_dir.glob("*.json"))
    if batches:
        missing=set(batches)-{p.stem for p in queue_files}
        require(not missing,f"Unknown queue batches {sorted(missing)}")
        queue_files=[p for p in queue_files if p.stem in set(batches)]
    for queue in queue_files:
        if "sealed" in queue.stem.lower() or "test" in queue.stem.lower():
            continue
        for case in load(queue):
            fork=Path(case["fork"])
            instance=fork.parents[2].name+"/"+fork.parents[1].name
            if instance not in pool:
                continue
            require(case["name"]==instance.replace("/","-")+"-"+fork.name,"Registered fork id mismatch")
            args=case["args"]
            for arm in args[args.index("--arms")+1:]:
                if arm.startswith("--"):
                    break
                if arm not in ARMS or arm=="A0" and "--act-checkpoint" in args:
                    continue
                if arm=="A3" and "--teacher" in args and args[args.index("--teacher")+1] in {
                    "open_only","open_hold","fixed_sequence","delta_only"}:
                    continue
                folder=study/"forks"/queue.stem/case["name"]/arm
                scope=pool[instance];tick=int(fork.name)
                yield {"batch":queue.stem,"arm":arm,"path":str(folder),"fork":str(fork),
                       "instance":instance,"tick":tick,"suite":scope["suite"],"original_task":scope["original_task"],
                       "category":scope["category"],"difficulty":scope["difficulty"],"stage":scope["stages"].get(tick),
                       "split":scope["split"],"registered_teacher":args[args.index("--teacher")+1] if "--teacher" in args else None}


def reviews(folder):
    out=defaultdict(list)
    if folder.is_dir():
        for path in sorted(folder.rglob("review.json")):
            verdict=load(path)
            ann=path.with_name("annotation.json")
            if isinstance(verdict,dict) and not ({"proof_sha256","semantic_target","eligible_levels","annotation_sha256"} & verdict.keys()):
                # Other observers also publish review.json, with a different unit of evidence.
                continue
            require(isinstance(verdict,dict) and "proof_sha256" in verdict and ann.is_file(),
                    f"Incomplete independent semantic review: {path}")
            out[verdict["proof_sha256"]].append((path,ann))
    return out


def four_views(arm, frames, checks, name):
    marked={}
    for c in checks:
        k=c["phase"],c["camera"]
        require(k not in marked, "Duplicate semantic annotation of a view")
        if c.get("ambiguous"):
            marked[k]=False
            continue
        # Validate all coordinates, image digests and masks using the independent reviewer.
        fr=frames[c["phase"]];sel=fr["selections"].get(name,{}).get(c["camera"],{})
        if not sel.get("mask"):
            marked[k]=False
            continue
        with Image.open(local(arm,sel["mask"])) as im:
            mask=np.asarray(im)>0
        x,y=c["inside_click"]; x0,y0,x1,y1=c["box_xyxy"]
        require(mask.shape==(256,256), "Unexpected public mask dimensions")
        frac=mask[y0:y1+1,x0:x1+1].sum()/max(mask.sum(),1)
        marked[k]=bool(mask[y,x] and frac>=.75)
    return set(marked)=={(ph,cam) for ph in ("before","after") for cam in CAMERAS} and all(marked.values())


def semantic_binding(folder, proof, proof_sha, indexed, *, frames=None, binding=None):
    recorded=[]
    base={l for l in LEVELS if proof["levels"][l]["status"]=="supported"}
    if not indexed:
        return [], "awaiting_independent_review" if base else "no_positive_geometric_level", recorded
    frames=frames or {ph:load(local(folder,f"physical_frames/t{proof[ph+'_tick']:06d}/frame.json")) for ph in ("before","after")}
    eligible=base.copy()
    status="reviewed"
    for vf, af in indexed:
        require(af.is_file(),"Missing source annotation")
        v,a=load(vf),load(af)
        require(v["proof_sha256"]==a["proof_sha256"]==proof_sha and v["reviewer"]==a["reviewer"] and a["reviewer"]
                and v["annotation_sha256"]==file_sha256(af) and a["target"]==proof["target"]
                and a.get("goal")==proof.get("goal"), "Semantic reviewer identity or digest mismatch")
        require(all(v.get(k)==value and a.get(k)==value for k,value in (binding or {}).items()),"Unbound intermediate-frame review")
        name=proof["target"]
        target=judge(folder,frames,a["checks"],name)
        goal=judge(folder,frames,a.get("goal_checks",[]),proof["goal"]) if proof.get("goal") else "unknown"
        require(target==v["semantic_target"] and goal==v["semantic_goal"],"Semantic verdict replay mismatch")
        expected={l for l in base if target=="supported" and (l!="L4" or goal=="supported")}
        require(expected==set(v["eligible_levels"]),"Unsupported semantic level in reviewer output")
        target_both=target=="supported" and four_views(folder,frames,a["checks"],name)
        goal_both=goal=="supported" and four_views(folder,frames,a.get("goal_checks",[]),proof["goal"])
        if not target_both:
            status="contradicted_identity" if target=="contradicted" else "ambiguous_or_incomplete_dual_view"
            eligible.clear()
        elif not goal_both:
            eligible.discard("L4")
        eligible.intersection_update(expected)
        recorded.append({"verdict":str(vf),"annotation":str(af),"reviewer":v["reviewer"],"semantic_target":target,
                         "semantic_goal":goal,"target_four_frames":target_both,"goal_four_frames":goal_both,
                         "annotation_sha256":v["annotation_sha256"],"verdict_sha256":file_sha256(vf)})
    return sorted(eligible),status,recorded


def task_relevance(proof, instruction, indexed):
    """A visible wrong payload can move physically without advancing the instructed manipulation."""
    observed=[]
    for _,annotation in indexed:
        a=load(annotation)
        if not a.get("task_relevance"):
            continue
        role=a["task_relevance"]
        require(role in {"intended_target","justified_subtask","wrong_object","unknown"}
                and a.get("instruction")==instruction and isinstance(a.get("rationale"),str) and a["rationale"].strip(),
                "Semantic task role review is not bound to the public instruction")
        observed.append(role)
    if observed:
        role=(observed[0] if len(set(observed))==1 else "unknown")
        return role, "independent_task_role_annotation"
    # Literal identity with a public instruction target suffices when the semantic reviewer
    # confirmed that exact name visually. A descriptive alias or potentially wrong payload
    # requires the independent public task role annotation.
    targets, goal=task_targets(instruction)
    if proof["target"] in targets and (proof.get("goal") is None or proof.get("goal")==goal):
        return "intended_target","literal_public_task_target"
    return "unknown","descriptive_target_requires_role_review"


def calibrated_views(folder, decisions, events):
    references=lines(folder/"physical_decisions.jsonl") if events else []
    require(len(references)==len(decisions)==len(events),"Missing decision-time RGB-D frames")
    frames={}
    for d,e,ref in zip(decisions,events,references):
        require(ref["decision"]==e["turn"] and ref["tick"]==e["tick"], "Depth is from a different policy tick")
        if e["tick"] not in frames:
            fr=load(local(folder,ref["frame"]))
            require(fr["tick"]==e["tick"] and set(fr["cameras"])==set(CAMERAS),"Incomplete calibrated observation")
            digests={}
            assets={}
            for cam in CAMERAS:
                sensor=fr["cameras"][cam]
                rgb=local(folder,sensor["rgb"]); depth=local(folder,sensor["depth"])
                cal=sensor["calibration"]
                require(cal["depth_units"]=="meter" and len(cal["intrinsics_3x3"])==9 and len(cal["camera_to_robot_base_4x4"])==16,
                        "Missing metric calibration")
                raw=np.load(depth,allow_pickle=False,mmap_mode="r")
                require(raw.shape in {(256,256),(256,256,1)}, "Invalid public depth dimensions")
                assets[cam]={"rgb_sha256":file_sha256(rgb),"depth_sha256":file_sha256(depth),
                             "calibration_sha256":fingerprint(cal),"rgb":sensor["rgb"],"depth":sensor["depth"]}
                with Image.open(rgb) as pic:
                    digests[cam]=fingerprint_frame(pic)
            frames[e["tick"]]=(digests,assets,file_sha256(local(folder,ref["frame"])))
        digests,assets,frame_sha=frames[e["tick"]]
        ref.update(frame_sha256=frame_sha, sensors=assets)
        for cam,filename in zip(CAMERAS,d["images"]):
            with Image.open(local(folder,filename)) as pic:
                require(fingerprint_frame(pic)==digests[cam],"Teacher and training decision cameras differ")
    return references


def fingerprint_frame(im):
    import hashlib
    return hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


@lru_cache(maxsize=128)
def tracked_source(revision, filepath):
    require(len(revision)==40 and all(c in "0123456789abcdef" for c in revision), "Invalid run revision")
    root=RUA_ROOT
    try:
        blob=subprocess.check_output(["git","-C",str(root),"show",revision+":"+filepath],stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError as exc:
        raise ValueError("Missing registered geometry teacher source") from exc
    return hashlib.sha256(blob).hexdigest()


def evaluate_teacher(a, r):
    folder=Path(a["path"])
    events=lines(folder/"option_events.jsonl")
    decisions=lines(folder/"lite_decisions.jsonl") if events else []
    references=calibrated_views(folder,decisions,events)
    teacher=r["teacher"]
    require(teacher and teacher.get("sha256"),"Missing teacher provenance")
    if a["arm"]=="TA":
        require(teacher["kind"]=="interactive_codex", "Unverified T2 service")
        a["teacher_class"]="T2"
        a["request_response_sha256"]=audit_session(folder,decisions)
        if teacher.get("model"):
            argv=load(folder.parent/"invocation.json")["arguments"]
            record=Path(argv[argv.index("--session-provenance")+1])
            meta=load(record)
            require(file_sha256(record)==teacher.get("session_registration_sha256") and
                    meta["requested_model"]==teacher["model"] and meta["agent"]==teacher["session_agent"] and
                    meta["source"]=="native_collaboration_session" and
                    Path(meta["public_room"]).resolve()==Path(argv[argv.index("--teacher-room")+1]).resolve(),
                    "Session model is not bound to the observed public requests")
    else:
        inv=load(folder.parent/"invocation.json")
        recipe=teacher["variant"];module=teacher["module"]
        hashed={**inv.get("source_sha256",{}),**inv.get("physical_sources",{})}
        physical_recipe=(recipe=="physical_t1" or recipe=="physical_t3" or recipe.startswith("physical_t3_"))
        named_extensions={"physical_t3_pinch":"agent_harness.pinch_teacher",
                          "physical_t3_retreat":"agent_harness.placement_retreat"}
        require(teacher["kind"]=="verified_geometry" and recipe==a["registered_teacher"] and recipe.isidentifier()
                and physical_recipe and (module.startswith("agent_harness.physical_") or named_extensions.get(recipe)==module) and len(module.split("."))==2
                and module.split(".")[-1].isidentifier() and inv["teacher"]==teacher,
                "Teacher identity differs from the registered physical recipe")
        relative=module.replace(".","/")+".py"
        source=hashed.get(relative)
        if source is None:
            source=tracked_source(inv["code_revision"],relative)
            a["teacher_source_checked_against"]="captured Git revision"
        else:
            a["teacher_source_checked_against"]="run manifest physical source digest"
        require(source==teacher["sha256"],"Teacher source bytes differ from the physical run")
        a["teacher_class"]="T1" if recipe=="physical_t1" else "T3"
    a["teacher"]=teacher
    a["public_instruction"]=decisions[0]["instruction"] if decisions else None
    a["raw_sha256"]={f:file_sha256(folder/f) for f in ("lite_decisions.jsonl","option_events.jsonl","result.json",
                    "restore-proof.json","physical_decisions.jsonl") if (folder/f).is_file()}
    a["sensors"]=references
    a["decision_count"]=len(events)
    a["programs"]=dict(Counter(t["receipt"]["call"] or "invalid" for t in events))
    a["actual_corrections"]=sum(t["receipt"]["call"]=="correct" and t["receipt"]["executed"] for t in events)
    a["refusals"]=dict(Counter(str(t["receipt"]["error"]) for t in events if not t["receipt"]["ok"]))
    return events,decisions


def inspect_intervals(a, events, indexed):
    """Separate genuine model verifies from an evaluator-only terminal read and interior motor ticks."""
    folder=Path(a["path"]); intervals=[]; unknown=0
    sources=[]
    for i,e in enumerate(events):
        if e["receipt"]["call"]=="verify":
            sources.append((i,e["tick"],e["receipt"]["value"],"model_verify",None))
    terminal=folder/"terminal_public_measurement.json"
    if terminal.is_file():
        end=load(terminal);op=end["decision_turn"]
        require(end["source"]=="host_readonly_after_last_physical_step" and end["physical_steps"]==0
                and op==len(events)-1 and op>=0 and events[op]["receipt"]["call"]=="correct"
                and events[op]["receipt"]["executed"] and events[op]["after_tick"]==end["tick"],
                "Terminal measurement is not a read-only observation of the final correction")
        sources.append((None,end["tick"],end["public_verification"],"host_readonly_after_last_physical_step",op))
    for verify_turn,tick,value,source,final_op in sources:
        outer=value.get("physical_progress") or {}
        opening=value.get("opening_track") or {}
        candidates=[]
        if final_op is not None and (outer or opening):
            require(load(terminal)["ok"], "Rejected terminal measurement is not a positive interval")
        if outer.get("evidence_file"):
            file=local(folder,outer["evidence_file"])
            proof,identity=load_record(file)
            require(all(proof.get(k)==v for k,v in outer.items() if k!="evidence_file"),"Published full-interval proof differs")
            candidates.append((file,None,proof,identity))
        if opening.get("evidence_file"):
            file=local(folder,opening["evidence_file"])
            records=load(file); chain=opening["ticks"]
            require(opening["source"]=="actual_opening_steps" and chain[-1]==tick and chain==sorted(set(chain))
                    and len(chain)-1==opening["intervals"],"Invalid opening source")
            allowed=set(zip(chain,chain[1:]))
            for j in range(len(records)):
                proof,identity=load_record(file,j)
                require((proof["before_tick"],proof["after_tick"]) in allowed,"Unbound opening subinterval")
                candidates.append((file,j,proof,identity))
        if not candidates:
            unknown+=1
        for file,index,proof,identity in candidates:
            lo,hi=proof["before_tick"],proof["after_tick"]
            start=outer["before_tick"] if index is None else opening["ticks"][0]
            end=tick
            require(start<=lo<hi<=end and (index is not None or (lo,hi)==(start,end)), "No matching real motor epoch")
            prior=events[:verify_turn] if verify_turn is not None else events
            which=[j for j,e in enumerate(prior) if e["receipt"]["call"]=="correct" and e["receipt"]["executed"]
                   and (e["tick"], e["after_tick"])==(start,end) and e["receipt"]["steps"]==end-start]
            require(len(which)==1 and (final_op is None or which[0]==final_op),"Cannot attribute interval to one actual correction")
            op=which[0];params=parse_call(events[op]["program"])[1]
            if index is not None:
                require(params["operation"]=="gripper" and params["parameters"]["command"]=="open","Wrong action for jaw-opening report")
            if any(v["status"]=="supported" for v in proof["levels"].values()):
                require(proof["association"]=="supported" and len(proof["cross_view_identity"])==2 and
                        all(v["status"]=="supported" for v in proof["cross_view_identity"]), "Uncorroborated cross-view identity")
            frames,endpoints=sensor_frames(folder,proof,file,index)
            binding={"source_file_sha256":file_sha256(file),"source_index":index,"endpoint_files":endpoints} if index is not None else {}
            # Identical row content can appear in distinct immutable source lists
            # after independent repeats. Never transplant a review bound elsewhere.
            refs=[(vf,af) for vf,af in indexed.get(identity,[])
                  if all(load(vf).get(k)==expected for k,expected in binding.items())]
            seen,why,review=semantic_binding(folder,proof,identity,refs,frames=frames,binding=binding)
            role,basis=task_relevance(proof,a["public_instruction"],refs)
            named=params.get("target")
            if named is not None and named!=proof["target"] or index is not None and proof["target"]!=opening["target"]:
                role,basis="unknown","verification_names_a_different_object"
            good=seen if role in ("intended_target","justified_subtask") else []
            unknown+=int(not good)
            intervals.append({"path":str(file),"sha256":identity,"source_file_sha256":file_sha256(file),"source_index":index,
                "frame_bindings":endpoints,"measurement_source":source,"terminal_measurement_sha256":file_sha256(terminal) if final_op is not None else None,
                "before_tick":lo,"after_tick":hi,"option_motor_start":start,"option_motor_end":end,
                "verify_turn":verify_turn,"correct_turn":op,"target":proof["target"],"goal":proof.get("goal"),
                "original_levels":proof["levels"],"semantic_status":why,"named_entity_levels":seen,"reviewed_levels":good,
                "task_relevance":role,"task_relevance_basis":basis,"semantic_reviews":review,
                "entity_displacement_m":proof.get("object_displacement_m"),"resolution_m":proof.get("resolution_m"),
                "control_steps":hi-lo,"parent_correction_steps":end-start})
    a["unknown_verifications"]=unknown
    a["intervals"]=intervals


def classify(a, events):
    """A rejected or unverified motion never becomes a positive action target."""
    labels={v:{} for v in PHYSICAL_VARIANTS}
    proofs=defaultdict(list)
    for interval in a["intervals"]:
        if interval["reviewed_levels"]:
            proofs[interval["correct_turn"]].append(interval)
    native=a["controls"].get("A0",{}).get("outcomes",[])
    broken=(True in native and not a["success"])
    a["broke_native_success"]=broken
    a["no_progress_after_motion"]=bool(a["option_ticks"] and not proofs)
    a["contradicted_identity_intervals"]=sum(v["semantic_status"]=="contradicted_identity" or v.get("task_relevance")=="wrong_object" for v in a["intervals"])
    a["contradicted_physical_verifications"]=sum(any(x["status"]=="contradicted" for x in v["original_levels"].values()) for v in a["intervals"])
    a["zero_step_native_success"]=bool(native==[True] and a["success"] and a["option_ticks"]==0)
    a["paired_direct_act"]=bool(a["zero_step_native_success"] and len(events)==1
                                and events[0]["receipt"]["call"]=="return_act" and events[0]["receipt"]["ok"])
    if broken:
        # No positive action target from a damaging episode. Its genuine, later
        # handoff following an observed refusal can supervise how to stop harm.
        # Never synthesize an earlier return_act at the start of the fork.
        if len(events)>1:
            last=events[-1]["receipt"]; prev=events[-2]["receipt"]
            if last["call"]=="return_act" and last["ok"] and not last["executed"] and not prev["ok"]:
                labels["S8"][len(events)-1]="hard_negative_return_after_refusal_on_broken_native_success"
        return labels
    previous=None
    for i,e in enumerate(events):
        rec=e["receipt"];call=rec["call"];cat=None;minimum=None
        if call=="correct" and i in proofs:
            levels=sorted({l for it in proofs[i] for l in it["reviewed_levels"]})
            cat="physical_correct/"+",".join(levels);minimum="S6"
        elif call=="inspect" and rec["ok"] and any(i<j and all(p["after_tick"]==e["tick"] for p in events[i:j]) for j in proofs):
            cat="ground_for_confirmed_correction";minimum="S6"
        elif call=="verify" and rec["ok"] and i>0 and previous["call"]=="correct" and previous["executed"]:
            cat="verify_confirmed" if any(it["verify_turn"]==i and it["reviewed_levels"] for it in a["intervals"]) else "verify_actual_motion_unknown"
            minimum="S7"
        elif call=="return_act" and rec["ok"] and proofs and i>max(proofs):
            cat="handoff_after_confirmed_correction";minimum="S7"
        elif call=="inspect" and i and rec["ok"] and ((not previous["ok"]) or (
                previous["call"]=="verify" and previous["value"].get("physical_progress",{}).get("association") in {"unknown","contradicted"})):
            target=rec["value"].get("target") or {}
            prior_target=(previous["value"].get("target") or {}) if previous.get("value") else {}
            changed_target=(target.get("name")!=prior_target.get("name"))
            geometry_gained=target.get("valid") and (not prior_target.get("valid") or target.get("center_m") is not None and prior_target.get("center_m") is None)
            seen_same=any(t["program"]==e["program"] and t["tick"]==e["tick"] for t in events[:i])
            if target.get("valid") and not seen_same and (changed_target or geometry_gained):
                cat="relocalize_after_failure_or_unknown";minimum="S7"
        elif call=="return_act" and rec["ok"]:
            if i==0 and a["paired_direct_act"]:
                cat="direct_act_preserved_paired_success";minimum="S8"
            elif i and (not previous["ok"] or previous["call"]=="verify" and not any(
                    it["verify_turn"]==i-1 and it["reviewed_levels"] for it in a["intervals"]) or
                    any(not x["receipt"]["ok"] for x in events[max(i-3,0):i])):
                cat="handoff_after_failing_or_unknown_effect";minimum="S8"
        if cat:
            for name in PHYSICAL_VARIANTS[PHYSICAL_VARIANTS.index(minimum):]:
                labels[name][i]=cat
        previous=rec
    return labels


def scan(study, extra, selected_queues, review_dir):
    pool,cohort_hashes=cohort(study,extra)
    indexed=reviews(review_dir)
    ledger=[]; controls=defaultdict(lambda:defaultdict(list)); teachers={}
    for a in inventory(study,pool,selected_queues):
        folder=Path(a["path"]);f=folder/"result.json"
        a["status"]="missing"
        if f.is_file():
            try:
                r=audit_arm(f)
                require((r["instance"],r["tick"],r["split"],r["original_task"],r["arm"])==
                        (a["instance"],a["tick"],a["split"],a["original_task"],a["arm"]),"Attempt changed enrollment")
                inv=load(folder.parent/"invocation.json")
                require(Path(inv["fork"]).resolve()==Path(a["fork"]).resolve(), "Fork path changed")
                a.update(status="valid",key=match_key(r),state_hash=r["state_hash"],stage=r["stage"],category=r["perturbation"],
                         difficulty=r["difficulty"],teacher=r.get("teacher"),success=r["success"],option_ticks=r["option_ticks"],
                         suffix_ticks=r["suffix_ticks"],code_revision=inv["code_revision"],perception_mode=inv["perception_mode"],
                         first_proposal_sha256=r["first_proposal_sha256"],design_sha256=r["design_sha256"],
                         video=str(folder/"episode.mp4"),end_to_end_s=r["end_to_end_s"],reason=r["reason"])
                if a["arm"] in ("TA","A3"):
                    require(inv["perception_mode"].startswith("physical"), "Nonphysical harness in teacher attempt")
                    teacher_events=evaluate_teacher(a,r)
                    inspect_intervals(a,teacher_events[0],indexed)
                    teachers[a["path"]]=teacher_events
                else:
                    controls[a["key"]][a["arm"]].append({"path":a["path"],"success":r["success"],
                            "requested_hold_steps":r.get("requested_hold_steps"),"option_ticks":r["option_ticks"]})
            except (ValueError, KeyError, IndexError, OSError, TypeError) as exc:
                a["status"]="ineligible"
                a["audit_error"]=str(exc)
        elif (folder/"interrupted.json").exists():
            a["status"]="interrupted";a["audit_error"]=load(folder/"interrupted.json")["error"]
        ledger.append(a)
    for a in ledger:
        if a["status"]!="valid" or a["path"] not in teachers:
            continue
        a["controls"]={}
        for mode, peers in controls[a["key"]].items():
            canonical=[v for v in peers if mode!="A1" or v["requested_hold_steps"] is None]
            a["controls"][mode]={"outcomes":sorted({v["success"] for v in canonical}),"runs":peers}
        a["classifications"]=classify(a,teachers[a["path"]][0])
    return cohort_hashes,ledger,teachers


def archive_rows(bank, count):
    cfg=load(bank.parent/"S5-expanded/config.json")
    for fname,h in cfg["source_sha256"].items():
        require(file_sha256(bank/fname)==h, "Old grounding source differs from S5 training")
    manifests=load(bank/"manifest.json")
    require(file_sha256(bank/"attempts.jsonl")==manifests["files_sha256"]["attempts.jsonl"],"Old S5 attempts mismatch")
    old={a["state_hash"]:a for a in lines(bank/"attempts.jsonl") if a.get("exported_turns")}
    chosen=[]
    for sp in ("train","dev"):
        buckets=defaultdict(list)
        for row in lines(bank/f"{sp}.jsonl"):
            state=row["state_id"];turn=row["turn"];a=old[state]
            require(row["split"]==sp==split_for(row["suite"],row["original_task"]),"Old data crosses split")
            label=a["labels"][str(turn)]
            if label!="ground" and not label.startswith("correct/"):
                continue
            buckets[(row["suite"],row["original_task"])].append((row,label,a))
        for v in buckets.values():
            v.sort(key=lambda it:fingerprint(["physical-v2-replay",it[0]["state_id"],it[0]["turn"]]))
        ordered=sorted(buckets,key=lambda k:fingerprint(["physical-v2-group",k]))
        for i in range(max((len(v) for v in buckets.values()),default=0)):
            for group in ordered:
                if i<len(buckets[group]) and sum(r[0]["split"]==sp for r in chosen)<count:
                    row,label,a=buckets[group][i]
                    require(all(file_sha256(Path(p))==sha for p,sha in zip(row["images"],a["image_sha256"][str(row["turn"])])),
                            "Old training pixels differ from admitted S5 source")
                    chosen.append((row,"S5_replay/"+label,str(Path(a["path"]).parent)))
    return chosen


def checked_row(variant,row):
    program=row["program"]
    require(validation(variant,decode_for(variant,supervision(variant,program)))==validation(variant,program),"Changed controller semantics")
    chat=row_chat(row,variant)
    scene=json.loads(chat[1]["content"][-1]["text"])
    # Do not pass semantic review, source hashes, returns or future frames to the shared VLM.
    require(not {"reviewer","review","official_success","state_hash","future","split","original_task"} & set(scene),
            "Host-only metadata entered deployment prompt")
    if variant in ("S6","S6PX"):
        require(set(scene)<={"task","target","goal","robot","last_operation","proprio_xyz_rotvec_fingers","release_window","current_pixels"},
                "History entered S6 measurement-only ablation")
    else:
        require(scene["executed_actions"]==np.asarray(row["executed_actions"][-8:]).round(4).tolist(),
                "Student action history differs from actual past commands")
    source = fingerprint([chat[0]["content"][0]["text"],scene])
    probe = {**row,"program":"FUTURE_PROGRAM","official_success":True,"reviewer":"FUTURE_REVIEWER",
             "category":"training-only","state_id":"FUTURE_ID","split":"FUTURE_SPLIT","next_receipt":"FUTURE_RECEIPT"}
    inputs = [part["image"] for part in chat[1]["content"][:2]]
    from rua_dualmode.libero.agent_harness.lite_wire import build_chat
    live = build_chat(variant,row["instruction"],inputs,row["proprio"],probe)
    require(live[0]==chat[0] and live[1]["content"][-1]==chat[1]["content"][-1], "Label or audit information entered the prompt")
    return source


def choose(ledger):
    # One teacher per snapshot for all three ablations. Positive physical evidence
    # takes precedence, followed by verified recovery decisions and the armed teacher ID.
    by_state=defaultdict(list)
    for a in ledger:
        if a.get("classifications") and a["classifications"]["S8"]:
            by_state[a["state_hash"]].append(a)
    def rank(a):
        labels=a["classifications"]
        return (-sum(x.startswith("physical_correct/") for x in labels["S6"].values()),
                -int(a["paired_direct_act"]), -int(a["broke_native_success"] and bool(labels["S8"])),
                -len(labels["S7"]),-len(labels["S8"]),
                fingerprint(["physical-sft-choose-v1",a["batch"],a["arm"],a["state_hash"]]))
    return [min(group,key=rank) for group in by_state.values()]


def export(study, bank, destination, review_dir, extra, batches, legacy_rows, *, pixel_wire=False):
    cohorts,ledger,teachers=scan(study,extra,batches,review_dir)
    old=archive_rows(bank,legacy_rows)
    selected=choose(ledger)
    destination.parent.mkdir(parents=True,exist_ok=True)
    require(not destination.exists(),f"Release already exists {destination}")
    with tempfile.TemporaryDirectory(dir=destination.parent,prefix="physical-export-") as tmp:
        tmp=Path(tmp); prepared=tmp/"staging"; prepared.mkdir()
        emit_lines(prepared/"attempts.jsonl",ledger)
        reports={}
        for variant in PHYSICAL_VARIANTS:
            model_wire=variant+"PX" if pixel_wire else variant
            out=prepared/variant;out.mkdir()
            data={s:[] for s in ("train","dev")}
            sources=[];counts={s:Counter() for s in data}
            def record(row, kind, folder, proof=None):
                split=row["split"]
                prompt_hash=checked_row(model_wire,row)
                data[split].append(row);counts[split][kind]+=1
                sources.append({"split":split,"row_index":len(data[split])-1,"source":folder,"state_id":row["state_id"],
                                "turn":row["turn"],"label":kind,"program":row["program"],"prompt_text_sha256":prompt_hash,
                                "images_sha256":[file_sha256(Path(p)) for p in row["images"]],"physical_proofs":proof or []})
            for a in selected:
                folder=Path(a["path"]);events,decisions=teachers[a["path"]]
                for i,kind in sorted(a["classifications"][variant].items()):
                    d=decisions[i]; row={**d,"images":[str(local(folder,p)) for p in d["images"]],"split":a["split"],
                            "state_id":a["state_hash"],"suite":a["suite"],"original_task":a["original_task"]}
                    proof=[it["sha256"] for it in a["intervals"] if it["reviewed_levels"] and it["correct_turn"]==i]
                    record(row,kind,str(folder),proof)
            used={(row["state_id"],row["turn"]) for group in data.values() for row in group}
            for row,label,folder in old:
                if (row["state_id"],row["turn"]) not in used:
                    record(row,label,folder)
            physical={s:sum(v for k,v in counts[s].items() if k.startswith("physical_correct/")) for s in data}
            for split,rows in data.items():
                require(len({(r["state_id"],r["turn"]) for r in rows})==len(rows),"Duplicate SFT sample")
                emit_lines(out/f"{split}.jsonl",rows)
            emit_lines(out/"sources.jsonl",sources)
            approved_states={r["state_id"] for r in sources if r["split"]=="train" and r["label"].startswith("physical_correct/")}
            reports[variant]={"source":f"physical-v2/{variant}: archived S5 plus actual audited current teachers",
                "variant":variant,"model_variant":model_wire,"status":"reviewed_physical_examples" if physical["train"] else "DIAGNOSTIC_ONLY_NO_CONFIRMED_TRAIN_L2_L4",
                "physical_positive_rows":physical,"train_physical_states":len(approved_states),
                "new_episode_coverage":{split:{
                    "instances":len({a["instance"] for a in selected if a["split"]==split and a["classifications"][variant]}),
                    "states":len({a["state_hash"] for a in selected if a["split"]==split and a["classifications"][variant]}),
                    "original_tasks":len({(a["suite"],a["original_task"]) for a in selected if a["split"]==split and a["classifications"][variant]}),
                    "stages":dict(Counter(a["stage"] for a in selected if a["split"]==split and a["classifications"][variant])),
                    "perturbations":dict(Counter(a["category"] for a in selected if a["split"]==split and a["classifications"][variant]))}
                    for split in data},
                "label_counts":counts,"rows":{k:len(v) for k,v in data.items()},
                "groups":{s:sorted({r["suite"]+'/'+r["original_task"] for r in rows}) for s,rows in data.items()},
                "files_sha256":{n:file_sha256(out/n) for n in ("train.jsonl","dev.jsonl","sources.jsonl")},
                "legacy_source":str(bank),"legacy_train_sha256":file_sha256(bank/"train.jsonl"),
                "ledger_sha256":file_sha256(prepared/"attempts.jsonl")}
            emit(out/"manifest.json", reports[variant])
        valid_teachers=[a for a in ledger if a["status"]=="valid" and a["arm"] in ("A3","TA")]
        coverage={key:dict(Counter(str(a[key]) for a in valid_teachers))
                  for key in ("teacher_class","split","category","stage","difficulty","success","reason")}
        recovery_types=Counter()
        for a in valid_teachers:
            recovery_types["with_actual_motor_motion"]+=int(a["option_ticks"]>0)
            recovery_types["unknown_or_unconfirmed_physical_effect"]+=int(a["no_progress_after_motion"])
            recovery_types["contains_rejected_or_failed_call"]+=int(bool(a["refusals"]))
            recovery_types["contains_contradicted_identity"]+=int(a["contradicted_identity_intervals"]>0)
            recovery_types["contains_contradicted_physical_measurement"]+=int(a["contradicted_physical_verifications"]>0)
            recovery_types["broke_native_success"]+=int(a["broke_native_success"])
            recovery_types["zero_step_native_success"]+=int(a["zero_step_native_success"])
            recovery_types["paired_direct_act"]+=int(a["paired_direct_act"])
        report={"schema":"physical-recovery-admissions-v2","cohorts":cohorts,"study":str(study),
                "valid_teacher_coverage":coverage,"attempt_failure_and_progress":dict(recovery_types),
                "unique_teacher_tasks":len({(a["suite"],a["original_task"]) for a in valid_teachers}),
                "unique_teacher_instances":len({a["instance"] for a in valid_teachers}),
                "reviews":str(review_dir),"legacy_source":str(bank),"legacy_decisions_per_split_cap":legacy_rows,
                "batches":sorted({r["batch"] for r in ledger}), "all_registered":dict(Counter(r["status"] for r in ledger)),
                "teacher_registered":dict(Counter(r["status"] for r in ledger if r["arm"] in ("A3","TA"))),
                "valid_teacher_states":len({r["state_hash"] for r in ledger if r["arm"] in ("A3","TA") and r["status"]=="valid"}),
                "interval_status":dict(Counter(it["semantic_status"] for r in ledger for it in r.get("intervals",[]))),
                "confirmed_levels":dict(Counter(l for r in ledger for it in r.get("intervals",[]) for l in it["reviewed_levels"])),
                "teacher_counts":dict(Counter(r.get("teacher_class","unknown") for r in ledger if r["arm"] in ("A3","TA"))),
                "admissions":reports,"attempts_sha256":file_sha256(prepared/"attempts.jsonl")}
        emit(prepared/"manifest.json",report)
        os.rename(prepared,destination)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",type=Path,required=True)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--permit",type=Path,required=True)
    p.add_argument("--reviews",type=Path)
    p.add_argument("--extra-cohort",type=Path,action="append",default=[])
    p.add_argument("--batches",nargs="+")
    p.add_argument("--legacy-rows",type=int,default=32,help="Maximum genuine old grounding/alignment rows per train/dev split")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pixel-wire",action="store_true",help="Enable the three shared physical pixel variants for this release")
    args=p.parse_args();require_permit(args.permit,"fit")
    require(args.legacy_rows>=0,"Negative sample cap")
    study=args.study.resolve()
    report=export(study,args.legacy.resolve(),args.out.resolve(),(args.reviews or study/"evidence/semantic").resolve(),
                  args.extra_cohort,args.batches,args.legacy_rows,pixel_wire=args.pixel_wire)
    print(json.dumps({"teacher_attempts":report["teacher_registered"],"levels":report["confirmed_levels"],
                      "admissions":{k:(r["status"],r["rows"]) for k,r in report["admissions"].items()}}))


if __name__=="__main__":
    main()
