"""Controlled Mode B at a registered C1 refusal; only the second source is new C2 inference."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.code_recovery.validator import ProgramError
from rua_dualmode.libero.agent_harness.lite_wire import record_decision
from rua_dualmode.libero.benchmark.libero_plus.config import CHECKOUT, ROOT, fingerprint, require_permit, require_prefix, verify_checkout
from rua_dualmode.libero.benchmark.libero_plus.preflight import check_environment
from rua_dualmode.libero.benchmark.libero_plus.rpc import Transport
from rua_dualmode.libero.benchmark.libero_plus.task_registry import Registry
from rua_dualmode.libero.evaluation.code_guard_probe_reuse import natural_plan, request_payload, saved_payload
from rua_dualmode.libero.evaluation.code_recovery_fork import arm_contract
from rua_dualmode.libero.evaluation.code_recovery_pairs import MATCH, audit_program, records, require
from rua_dualmode.libero.evaluation.code_recovery_policy import ProgramDecisions
from rua_dualmode.libero.evaluation.fork_libero_plus import fork_video
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.serve_code_recovery import CodeClient, code_identity
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery import code_guard_teacher as guard
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import evaluate_arm, start_digest, write_json

PROBE="Mode-B-C1-replay-C2-repair"
LIVE="fresh_Code-C2_response_to_live_guard"
BUDGET={"option_steps":128,"program_calls":16,"suffix_steps":16}


def read(p):
    return json.loads(Path(p).read_text())


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def preflight_binding(study,binding):
    fork=Path(binding["fork"]).resolve()
    meta=read(fork/"fork.json")
    spec=meta["context"]["spec"]
    part=split_for(spec["suite"],spec["original_task"])
    require(part in ("train","dev") and part==meta["context"]["split"]==binding["split"]
            and spec["original_task"]==binding["original_task"] and binding["selection_rule"]==guard.RULE,
            "Controlled repair is restricted to the registered train/development split")
    case=f"{spec['suite']}-{spec['instance_id']}-{meta['step']}"
    origin=(study/"causal_pairs/Code-C1-first"/case/"A4").resolve()
    require(origin==Path(binding["origin_arm"]).resolve(),"Wrong archived seed branch")
    require(fingerprint(meta)==(fork/"fork.sha256").read_text() and start_digest(meta)==binding["state_hash"],
            "Archive no longer describes the enrolled physical start")
    r,_=audit_program(origin)
    a,=records(origin/"code_attempts.jsonl")
    req,=[c for c in r["policy_calls"] if c["id"]==binding["origin_request_id"]]
    src=guard.read_source(binding)
    first=records(origin/"option_events.jsonl")[0]
    dec=records(origin/"lite_decisions.jsonl")[0]
    require(all(r[k]==binding[k] for k in ("state_hash","first_proposal_sha256","design_sha256"))
            and Path(r["fork"]).resolve()==fork and r["policy"]["adapter_variant"]=="Code-C1"
            and a["source_model"]==r["policy"]["adapter_sha256"]==binding["origin_model"]
            and req["mode"]=="CODE" and req["ok"] and a["request_id"]==req["id"]
            and a["source"]==req["raw_program"]==src and a["code_sha256"]==sha(src)
            and not dec["turns"] and guard.saved_signature(origin,dec)==binding["request_sha256"]
            and a["target"]==binding["target"] and guard.witnessed_named_open(src,binding["target"],[first]),
            "C1 source, observed refusal or public decision differs from registration")
    session=ProgramSession(src,target=binding["target"])
    require(session.next_call()==first["program"] and session.next_call(first["receipt"]) is None,
            "Archived program did not yield a completed failed attempt after the registered refusal")
    return case


class GuardProbe(guard.GuardRepairTeacher):
    def __init__(self,branch,binding,client):
        self.client=client
        super().__init__(branch,[binding])

    def _save(self):
        if self.attempts:
            self.attempts[0].update(program_origin=guard.REPLAY,fresh_model_generation=False,
                                    archived_request_id=self.binding["origin_request_id"],
                                    archived_checkpoint_sha256=self.binding["origin_model"])
        if len(self.attempts)>1:
            self.attempts[1].update(program_origin=LIVE,fresh_model_generation=True)
        ProgramDecisions._save(self)

    def _generate(self,obs,actions,turns):
        if not self.attempts:
            return super()._generate(obs,actions,turns)
        original=self.attempts[0]["source"]
        target=self.binding["target"]
        witnessed=guard.witnessed_named_open(original,target,turns)
        write_json(self.directory/"repair_input.json",{
            "live_guard_matched":witnessed,"public_request_sha256":guard.signature(obs.instruction,obs.proprio,actions,obs.tool_views()),
            "history_sha256":fingerprint(turns),"request_content_sha256":fingerprint(request_payload(obs,actions,turns,[original])),
            "previous_source_sha256":sha(original),
            "live_tool_feedback":turns,"model_instance":self.client.instance})
        if not witnessed:
            return None,LIVE,None
        previous=[original]
        new=self.client.code(obs,actions,turns,previous)
        call=self.client.calls[-1]
        require(call["mode"]=="CODE" and call["ok"] and call["raw_program"]==new
                and call["model_instance"]==self.client.instance, "Revision lacks its fresh frozen C2 RPC")
        return (new,target),self.client.identity["adapter_sha256"],call["id"]


class ProbeClient(CodeClient):
    recovery_request={}
    driver=None

    def lite(self,obs,actions,turns):
        call=self.driver.next_call(obs,actions,turns)
        self.recovery_request={}
        if call is not None and self.driver.attempts[-1]["request_id"] is not None:
            req=self.calls[-1]
            require(req["id"]==self.driver.attempts[-1]["request_id"] and req["mode"]=="CODE",
                    "Revision tool not owned by the live C2 inference")
            self.recovery_request=req
        if call is None:
            call="return_act('program ended')"
            write_json(self.driver.directory/"transport_handoff.json",{"turn":len(turns),"program":call})
        return call


def run_fork(study,registration,fork,checkpoint,url,instance,out,permit):
    for scope in ("policy","fork","perception"):
        require_permit(permit,scope)
    require_prefix("sim")
    check_environment();verify_checkout(CHECKOUT)
    from rua_dualmode.libero.tools.code_skill_lane import lease_owner
    lease=lease_owner()
    from rua_dualmode.libero.agent_harness.physical_bundle import PhysicalFusionRecovery
    from rua_dualmode.libero.agent_harness.physical_native_prefix import attach_native_sensors
    from rua_dualmode.libero.benchmark.libero_plus.reset_adapter import PlusWorld

    os.environ["PLUS_EXACT_GLASS"]="1"
    binding,=[r for r in read(registration) if Path(r["fork"]).resolve()==fork.resolve()]
    name=preflight_binding(study,binding)
    require(out.resolve().is_relative_to((study/"diagnostics/seeded-mode-b").resolve()) and out.name==name,
            "Probe artifacts must stay outside policy selection, student causal and RL enrollments")
    identity=code_identity(checkpoint)
    require(identity["adapter_variant"]=="Code-C2","Expected a frozen Code-C2 adapter")
    meta=read(fork/"fork.json");spec=meta["context"]["spec"]
    task,=Registry(CHECKOUT).select([f"{spec['suite']}/{spec['instance_id']}"])
    client=ProbeClient(identity,Transport(url));client.hello()
    require(client.instance==instance,"The shared C2/ACT service incarnation changed")
    out.mkdir(parents=True,exist_ok=False)
    inv=arm_contract(PROBE,identity)
    inv.update(registration_file=str(registration.resolve()),registration_sha256=file_sha256(registration),
               code_probe_sha256=file_sha256(Path(__file__)),guard_matcher_sha256=file_sha256(Path(guard.__file__)),
               shared_service_instance=instance,lease=lease,scope="controlled_repair_only",
               eligible_for_student_specific_rescue=False,eligible_for_router_rl=False)
    write_json(out/"invocation.json",inv)
    def world_factory(spec,directory):
        w=PlusWorld.open(spec,CHECKOUT,directory,permit,scope="fork")
        try:
            return attach_native_sensors(w,fork,directory,permit)
        except BaseException:
            w.close()
            raise
    def make_lite(world,directory,protocol):
        require(fingerprint(protocol)==binding["design_sha256"],"Different parent budget before intervention")
        current=client.calls[-1]
        require(current["mode"]=="ACT" and current["ok"] and current["model_instance"]==instance,
                "Missing initial native proposal on the shared C2 instance")
        from rua_dualmode.router.array_digest import digest
        import numpy as np
        require(digest(np.load(directory/"native_start.npy",allow_pickle=False))==binding["first_proposal_sha256"],
                "Live OFT initial action chunk differs from the registered C1 fork")
        client.driver=GuardProbe(directory,binding,client)
        return PhysicalFusionRecovery(world,directory,permit,scope="fork",control_steps=protocol["option_steps"],
                                     program_calls=protocol["program_calls"],suffix_steps=protocol["suffix_steps"])
    evaluate_arm(fork,out/"A4",task,"A4",client,world_factory,**BUDGET,record_world=fork_video,
                 make_lite=make_lite,record_decision=record_decision)


def different_ast(a,b):
    try:
        left,right=ast.parse(a),ast.parse(b)
    except (SyntaxError,ValueError,RecursionError):
        return None
    return ast.dump(left,include_attributes=False)!=ast.dump(right,include_attributes=False)


def audit(branch,binding):
    r=audit_arm(branch/"result.json")
    inv=read(branch.parent/"invocation.json")
    require(inv["variant"]==PROBE and inv["scope"]=="controlled_repair_only"
            and inv["eligible_for_student_specific_rescue"] is False and inv["eligible_for_router_rl"] is False
            and r["policy"]==inv["policy"] and r["policy"]["adapter_variant"]=="Code-C2"
            and r["split"] in ("train","dev") and all(r[k]==binding[k] for k in ("state_hash","first_proposal_sha256","design_sha256"))
            and Path(r["fork"]).resolve()==Path(binding["fork"]).resolve(),"Wrong controlled-repair origin, model, or fork")
    reg=Path(inv["registration_file"])
    require(file_sha256(reg)==inv["registration_sha256"] and binding in read(reg),"Changed seed enrollment")
    attempts=records(branch/"code_attempts.jsonl")
    events=records(branch/"option_events.jsonl")
    decisions=records(branch/"lite_decisions.jsonl") if events else []
    if not decisions:
        # The official restored episode may time out before a decision can be requested.
        require(not attempts and not r["option_ticks"], "Absent public decisions with recorded program execution")
        raise ValueError("No public decision available for controlled-repair audit")
    lite=records(branch/"lite_calls.jsonl")
    require(len(lite)==len(events),"Missing original tool responses")
    design=read(branch/"design.json")
    remaining=min(design["option_steps"],design["tick_budget"]-design["suffix_steps"])
    for i,(l,e) in enumerate(zip(lite,events)):
        rec=e["receipt"];remaining-=rec["steps"]
        require(l["program"]==e["program"] and (l["before_tick"],l["after_tick"])==(e["tick"],e["after_tick"])
                and all(l[k]==v for k,v in rec.items()) and rec["remaining_calls"]==design["program_calls"]-i-1
                and rec["remaining_steps"]==remaining,"Receipt changed or option budget restarted")
    public=read(branch/"guard_replay.json")
    require(public["public_request_sha256"]==guard.saved_signature(branch,decisions[0]),"Changed initial public images")
    calls=r["policy_calls"]
    instance=inv["shared_service_instance"]
    require(instance==r["policy_instance"] and all(c.get("model_instance")==instance for c in calls if c["ok"])
            and calls[0]["mode"]=="ACT" and calls[0]["id"]==r["first_proposal_request"]["id"]
            and all(c["mode"] in ("ACT","CODE") for c in calls),"ACT and repair did not use one live OFT")
    rpc=[c for c in calls if c["mode"]=="CODE" and c["ok"]]
    src=guard.read_source(binding)
    exact=public["status"]=="public_input_exact"
    require(exact==(public["public_request_sha256"]==binding["request_sha256"])
            and len(attempts)<=2 and (not exact or (public["binding"]==binding and attempts))
            and (exact or (public["binding"] is None and not attempts)),"Unverified or unmatched seed replay")
    witness=False
    if attempts:
        seed=attempts[0]
        require(seed["source"]==src and seed["request_id"] is None and seed["program_origin"]==guard.REPLAY
                and seed["source_model"]==guard.REPLAY and not seed["fresh_model_generation"]
                and seed["archived_request_id"]==binding["origin_request_id"] and seed["archived_checkpoint_sha256"]==binding["origin_model"],
                "Seed was not the original archived response")
        witness=guard.witnessed_named_open(src,binding["target"],events[:seed["last_turn"]+1])
    revised=len(attempts)==2
    require(len(rpc)==int(revised) and (not revised or witness),"Used an ungrounded revision or second model")
    changed=ast_changed=None
    if revised:
        a=attempts[1];call,=rpc
        sent=read(branch/"repair_input.json")
        turn=a["first_turn"]
        # An invalid proposal still has a real host handoff at this decision tick.
        live=decisions[turn]
        require(turn==1 and a["revision_of"]==0 and a["program_origin"]==LIVE and a["fresh_model_generation"]
                and a["source_model"]==r["policy"]["adapter_sha256"] and a["source"]==call["raw_program"]
                and a["request_id"]==call["id"] and events[0]["end_mono_s"]<=call["start_mono_s"]<=call["end_mono_s"]
                and call["end_mono_s"]<=a["end_mono_s"]<=events[turn]["start_mono_s"]
                and sent["live_guard_matched"] and sent["model_instance"]==instance and sent["previous_source_sha256"]==sha(src)
                and sent["history_sha256"]==fingerprint(live["turns"]) and sent["live_tool_feedback"]==live["turns"]
                and sent["public_request_sha256"]==guard.saved_signature(branch,live)
                and sent["request_content_sha256"]==fingerprint(saved_payload(branch,live,src)), "Fresh revision input or output changed")
        changed=src!=a["source"]
        ast_changed=different_ast(src,a["source"])
    cursor=steps=0
    for i,a in enumerate(attempts):
        file=(branch/a["source_file"]).resolve()
        require(file.is_relative_to(branch.resolve()) and file_sha256(file)==a["code_sha256"]==sha(a["source"])
                and a["target"]==binding["target"] and a["first_turn"]==cursor and a["attempt"]==i
                and a["last_turn"]<len(events),"Source ledger changed")
        try:
            session=ProgramSession(a["source"],target=a["target"])
        except ProgramError:
            require(not a["validation"]["ok"] and a["last_turn"]==cursor-1,"Invalid repair issued tools")
            continue
        require(a["validation"]["ok"],"Validation record changed")
        receipt=None
        for j in range(cursor,a["last_turn"]+1):
            ev=events[j]
            require(session.next_call(receipt)==ev["program"] and ev.get("request_id")==a["request_id"],
                    "Source replay differs from a measured tool")
            receipt=ev["receipt"];steps+=receipt["steps"]
        cursor=a["last_turn"]+1
        if receipt is not None and not receipt["finished"]:
            try:
                subsequent=session.next_call(receipt)
            except ProgramError as exc:
                require(str(exc)==a.get("execution_error"),"Unrecorded execution failure")
            else:
                require(subsequent is None or (i==len(attempts)-1 and cursor==len(events) and
                        (r["handoff"]["done"] or r["option_deadline_error"] or cursor==design["program_calls"])),
                        "Program terminated with an unaccounted physical call")
    if cursor<len(events):
        require(len(events)==cursor+1 and events[-1]["program"]=="return_act('program ended')" and
                read(branch/"transport_handoff.json")=={"turn":cursor,"program":events[-1]["program"]},
                "Unattributed control outside the two attempts")
    require(steps==r["option_ticks"],"Unattributed physical steps")
    second=attempts[1] if revised else None
    span=events[second["first_turn"]:second["last_turn"]+1] if second else []
    return dict(fork=r["fork"],state_hash=r["state_hash"],split=r["split"],original_task=r["original_task"],
                first_proposal_sha256=r["first_proposal_sha256"],design_sha256=r["design_sha256"],seed_sha256=binding["source_sha256"],
                origin_request_id=binding["origin_request_id"],checkpoint_sha256=r["policy"]["adapter_sha256"],public_exact=exact,
                entry_origin="archived_C1_replay" if attempts else "public_input_unmatched",entry_request_id=None,
                entry_wall_s=attempts[0]["end_mono_s"]-attempts[0]["start_mono_s"] if attempts else None,entry_inference_s=None,
                repair_request_id=second["request_id"] if revised else None,repair_wall_s=second["end_mono_s"]-second["start_mono_s"] if revised else None,
                wall_scope="archived_entry_and_live_repair",independent_repeat=False,
                repair_request_content_sha256=sent["request_content_sha256"] if revised else None,
                live_guard_matched=witness,fresh_revision=revised,source_changed=changed,ast_changed=ast_changed,
                valid_revision=bool(second and second["validation"]["ok"]),first_revised_call=span[0]["receipt"]["call"] if span else None,
                repeated_guard=any(e["receipt"]["error"]==guard.GUARD for e in span),revision_steps=sum(e["receipt"]["steps"] for e in span),
                tokens=sum(c["tokens"] for c in rpc),model_inference_s=sum(c["inference_s"] for c in rpc),
                revision_tools=[{"call":e["receipt"]["call"],"ok":e["receipt"]["ok"],"steps":e["receipt"]["steps"],
                                 "error":e["receipt"]["error"]} for e in span],
                actual_suffix_ticks=r["suffix_ticks"],official_success=r["official_final_success"],total_wall_s=r["wall_s"],
                guard_feedback_sha256=fingerprint(decisions[1]["turns"]) if revised else None,
                repair_public_sha256=guard.saved_signature(branch,decisions[1]) if revised else None)


def report(folder,registration):
    run=read(folder/"registration.json")
    require(file_sha256(registration)==run["registration_sha256"],"Changed registered panel")
    result=[];missing=[]
    panel=read(registration)
    reused={}
    if run.get("natural_reuse_registration"):
        plan,reused=natural_plan(Path(run["study"]),Path(run["natural_reuse_registration"]),run["policy"],panel)
        require(plan==read(folder/"reuse-plan.json"),"Natural source no longer matches its pinned pre-run assignment")
    for binding in panel:
        fork=Path(binding["fork"]);name=f"{fork.parents[2].name}-{fork.parents[1].name}-{fork.name}"
        b=folder/name/"A4"
        if str(fork) in reused:
            require(not b.exists(),"Reused natural result also has a duplicate probe execution")
            result.append(reused[str(fork)])
            continue
        if (b/"result.json").exists():
            official=audit_arm(b/"result.json")
            require(official["policy"]==run["policy"],"This branch was collected under another repair checkpoint")
            if not official["option_calls"] and not (b/"guard_replay.json").is_file():
                missing.append({"fork":str(fork),"reason":"ended_before_public_entry","official_success":official["official_final_success"]})
            else:
                result.append(audit(b,binding))
        else:
            missing.append({"fork":str(fork),"interruption":read(b/"interrupted.json") if (b/"interrupted.json").exists() else None})
    splits={}
    for part in ("train","dev"):
        group=[r for r in result if r["split"]==part]
        n=sum(b["split"]==part for b in read(registration))
        splits[part]=dict(enrolled=n,valid=len(group),unscored=n-len(group),
                          live_guards=sum(r["live_guard_matched"] for r in group),fresh_revisions=sum(r["fresh_revision"] for r in group),
                          valid_changed_asts=sum(r["valid_revision"] and r["ast_changed"] is True for r in group),
                          repeated_guard=sum(r["repeated_guard"] for r in group),
                          revisions_with_measured_steps=sum(r["revision_steps"]>0 for r in group))
    return dict(family=PROBE,scope="controlled_repair_only",eligible_for_router_rl=False,eligible_for_student_specific_rescue=False,
                splits=splits,natural_reused=len(reused),entry_wall_calibration="Natural C2 generation and archived C1 replay charged separately; compare repair-only RPC latency across paths.",
                registration_sha256=run["registration_sha256"],
                checkpoint_sha256=run["policy"]["adapter_sha256"],enrolled=len(result)+len(missing),valid=len(result),
                public_matches=sum(r["public_exact"] for r in result),live_guard_matches=sum(r["live_guard_matched"] for r in result),
                fresh_revisions=sum(r["fresh_revision"] for r in result),changed_sources=sum(r["source_changed"] is True for r in result),
                changed_asts=sum(r["ast_changed"] is True for r in result),rows=result,unscored=missing)


def compare(first,second):
    require(first["registration_sha256"]==second["registration_sha256"],"Comparison needs the identical registered seed panel")
    before={r["fork"]:r for r in first["rows"]}
    matched=[];unmatched=[]
    for new in second["rows"]:
        old=before.get(new["fork"])
        keys=("state_hash","first_proposal_sha256","design_sha256","seed_sha256","origin_request_id",
              "guard_feedback_sha256","repair_public_sha256","repair_request_content_sha256")
        if not old or not(old["fresh_revision"] and new["fresh_revision"]) or any(old[k]!=new[k] for k in keys):
            unmatched.append(new["fork"]);continue
        matched.append({"fork":new["fork"],"split":new["split"],"original_task":new["original_task"],
                        "entry_origins":[old["entry_origin"],new["entry_origin"]],
                        "repair_inference_s":[old["model_inference_s"],new["model_inference_s"]],
                        "total_wall_same_entry_mechanism":old["entry_origin"]==new["entry_origin"],
                        "source_changed":[old["source_changed"],new["source_changed"]],"ast_changed":[old["ast_changed"],new["ast_changed"]],
                        "revision_steps":[old["revision_steps"],new["revision_steps"]],"official_success":[old["official_success"],new["official_success"]]})
    return dict(family=PROBE,first=first["checkpoint_sha256"],second=second["checkpoint_sha256"],enrolled=first["enrolled"],
                same_frozen_weights=first["checkpoint_sha256"]==second["checkpoint_sha256"],
                matched=len(matched),unpaired=first["enrolled"]-len(matched),rows=matched,unmatched_live_inputs=unmatched)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_subparsers(required=True,dest="mode")
    run=modes.add_parser("run",help="Execute one enrolled fork inside a leased C2 service session")
    for name in ("study","registration","fork","checkpoint","out","permit"):
        run.add_argument("--"+name,type=Path,required=True)
    run.add_argument("--rpc-url",required=True);run.add_argument("--instance",required=True)
    offline=modes.add_parser("report",help="Audit the original live responses and physics; no GPU or model loading")
    for name in ("run","registration","out"):
        offline.add_argument("--"+name,type=Path,required=True)
    offline.add_argument("--before",type=Path,help="Earlier run directory on the same registered inputs")
    a=p.parse_args()
    if a.mode=="run":
        run_fork(a.study.resolve(),a.registration,a.fork,a.checkpoint,a.rpc_url,a.instance,a.out,a.permit)
    else:
        result=report(a.run,a.registration)
        from rua_dualmode.libero.evaluation.causal_physical_recovery import save
        if a.before:
            result["paired_before"]=compare(report(a.before,a.registration),result)
        save(a.out,result)
        print(json.dumps(result["splits"]))


if __name__=="__main__":
    main()
