"""Verify equivalent, independently generated natural C2 repair inputs without rerunning physics."""
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image

from rua_dualmode.libero.benchmark.libero_plus.config import ROOT, fingerprint
from rua_dualmode.libero.benchmark.libero_plus.observation_adapter import Observation
from rua_dualmode.libero.benchmark.libero_plus.rpc import SCHEMA
from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program, records, require
from rua_dualmode.libero.evaluation.code_recovery_retries import TechnicalAssignments
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery import code_guard_teacher as guard
from rua_dualmode.training.code_recovery_contract import context


def request_payload(obs,actions,turns,previous):
    return {"observation":obs.wire(),"history":context(actions,turns,previous)}


def saved_payload(branch,decision,seed):
    # Lite stores tool-view RGB. /code transports native-view RGB and reconstructs
    # the tool-view orientation at the server. Undo the exact horizontal flip.
    rgb=[]
    for path in decision["images"]:
        with Image.open(branch/path) as frame:
            rgb.append(np.ascontiguousarray(np.asarray(frame.convert("RGB"))[:,::-1]))
    obs=Observation(*rgb,np.asarray(decision["proprio"],dtype=float),decision["instruction"])
    return request_payload(obs,decision["executed_actions"],decision["turns"],[seed])


def source_proof(inv):
    # Earlier RPC receipts retained raw return, id and timing but no request body.
    # Bind the exact client and server codec before reconstructing that body.
    names=("evaluation/code_recovery_policy.py","evaluation/serve_code_recovery.py","benchmark/libero_plus/rpc.py",
           "benchmark/libero_plus/observation_adapter.py","training/code_recovery_contract.py","agent_harness/lite_wire.py")
    hashes={}
    for rel in names:
        digest=inv["source_sha256"].get(rel)
        if digest is None:
            data=subprocess.check_output(["git","-C",str(ROOT),"show",inv["code_revision"]+":"+rel])
            digest=hashlib.sha256(data).hexdigest()
        require(digest==file_sha256(ROOT/rel),"Natural C2 request cannot be reconstructed using changed wire code")
        hashes[rel]=digest
    return hashes


def verify_natural(branch,binding,identity):
    from rua_dualmode.libero.evaluation.code_guard_probe import different_ast
    read=lambda p:json.loads(p.read_text())
    r,summary=audit_program(branch)
    inv=read(branch.parent/"invocation.json")
    require(inv["variant"]=="Code-C2" and r["policy"]==identity and summary["variant"]=="Code-C2" and
            r["split"]==binding["split"] in {"train","dev"} and r["original_task"]==binding["original_task"] and
            Path(r["fork"]).resolve()==Path(binding["fork"]).resolve(),"Natural result is not from the registered C2 fork")
    require(all(r[k]==binding[k] for k in ("state_hash","first_proposal_sha256","design_sha256")),
            "Different initial proposal, state or native suffix budget")
    calls=r["policy_calls"]
    instance=r["policy_instance"]
    require(calls[0]["mode"]=="ACT" and calls[0]["id"]==r["first_proposal_request"]["id"]
            and all(c.get("model_instance")==instance for c in calls if c["ok"]),
            "Natural arm crossed service incarnations")
    attempts=records(branch/"code_attempts.jsonl")
    events=records(branch/"option_events.jsonl")
    decisions=records(branch/"lite_decisions.jsonl")
    seed=guard.read_source(binding)
    why={"source":str(branch),"state_hash":r["state_hash"],"result_sha256":file_sha256(branch/"result.json"),
         "natural_initial_source_sha256":attempts[0]["code_sha256"] if attempts else None}
    if not attempts or attempts[0]["source"]!=seed:
        return {**why,"reuse":False,"reason":"natural_initial_program_differs"},None
    if len(attempts)!=2 or len(decisions)<2 or attempts[0]["first_turn"]!=0 or attempts[0]["last_turn"]!=0 or attempts[1]["first_turn"]!=1:
        return {**why,"reuse":False,"reason":"missing_single_refusal_then_revision"},None
    oracle=Path(binding["origin_arm"])
    archived=records(oracle/"option_events.jsonl")
    original=records(oracle/"lite_decisions.jsonl")
    g=events[0]
    if (guard.saved_signature(branch,decisions[0])!=binding["request_sha256"] or
            decisions[0]["turns"] or decisions[0]["executed_actions"]!=original[0]["executed_actions"] or
            not guard.witnessed_named_open(seed,binding["target"],[g]) or
            (g["program"],g["receipt"])!=(archived[0]["program"],archived[0]["receipt"])):
        return {**why,"reuse":False,"reason":"entry_or_real_guard_does_not_match_C1"},None
    previous,repair=attempts
    model=[c for c in calls if c["mode"]=="CODE"]
    if len(model)!=2 or any(not c["ok"] for c in model):
        return {**why,"reuse":False,"reason":"natural_code_requests_not_both_complete"},None
    initial_call,last=model
    require(initial_call["id"]==previous["request_id"] and initial_call["raw_program"]==seed and
            last["id"]==repair["request_id"] and last["raw_program"]==repair["source"] and
            g["end_mono_s"]<=last["start_mono_s"]<=last["end_mono_s"]<=repair["end_mono_s"]<=events[1]["start_mono_s"],
            "C2 revision is not the response following the observed rejection")
    if len(original)<2:
        return {**why,"reuse":False,"reason":"archived_C1_lacks_next_observation"},None
    payload=saved_payload(branch,decisions[1],seed)
    if (payload!=saved_payload(oracle,original[1],seed) or
            decisions[1]["turns"]!=[{"program":g["program"],"receipt":g["receipt"]}]):
        return {**why,"reuse":False,"reason":"complete_second_public_context_differs"},None
    codecs=source_proof(inv)
    request={"schema":SCHEMA,"instance":instance,"id":last["id"],**payload}
    proof={**why,"reuse":True,"reason":"verified_natural_C2_generation_and_repair","request_id":last["id"],
           "natural_entry_request_id":initial_call["id"],"initial_program_sha256":previous["code_sha256"],
           "entry_public_sha256":binding["request_sha256"],"receipt_sha256":fingerprint(g["receipt"]),
           "request_content_sha256":fingerprint(payload),"reconstructed_rpc_sha256":fingerprint(["/code",request]),
           "reconstruction_sources":codecs,"original_request_body_persisted":False,
           "raw_sources_sha256":{name:file_sha256(branch/name) for name in ("result.json","design.json","restore-proof.json",
               "code_attempts.jsonl","lite_decisions.jsonl","option_events.jsonl","lite_calls.jsonl","suffix_events.jsonl","executed_actions.npy")},
           "native_suffix_ticks":r["suffix_ticks"],"terminal":r["official_final_success"]}
    span=events[repair["first_turn"]:repair["last_turn"]+1]
    result=dict(fork=r["fork"],state_hash=r["state_hash"],split=r["split"],original_task=r["original_task"],
                first_proposal_sha256=r["first_proposal_sha256"],design_sha256=r["design_sha256"],seed_sha256=previous["code_sha256"],
                origin_request_id=binding["origin_request_id"],checkpoint_sha256=r["policy"]["adapter_sha256"],public_exact=True,
                entry_origin="natural_C2_generation",entry_request_id=initial_call["id"],repair_request_id=last["id"],
                entry_wall_s=previous["end_mono_s"]-previous["start_mono_s"],entry_inference_s=initial_call["inference_s"],
                repair_wall_s=repair["end_mono_s"]-repair["start_mono_s"],live_guard_matched=True,fresh_revision=True,
                source_changed=seed!=repair["source"],ast_changed=different_ast(seed,repair["source"]),
                valid_revision=repair["validation"]["ok"],first_revised_call=span[0]["receipt"]["call"] if span else None,
                repeated_guard=any(e["receipt"]["error"]==guard.GUARD for e in span),revision_steps=sum(e["receipt"]["steps"] for e in span),
                tokens=last["tokens"],model_inference_s=last["inference_s"],actual_suffix_ticks=r["suffix_ticks"],
                official_success=r["official_final_success"],total_wall_s=r["wall_s"],wall_scope="natural_entry_and_repair",
                revision_tools=[{"call":e["receipt"]["call"],"ok":e["receipt"]["ok"],"steps":e["receipt"]["steps"],"error":e["receipt"]["error"]} for e in span],
                guard_feedback_sha256=fingerprint(decisions[1]["turns"]),repair_public_sha256=guard.saved_signature(branch,decisions[1]),
                repair_request_content_sha256=fingerprint(payload),independent_repeat=False,natural_source=str(branch))
    return proof,result


def natural_plan(study,registration,identity,seed_panel):
    study=Path(study).resolve()
    source=Path(registration).resolve()
    require(source.parent.parent==study/"services","Natural-reuse registration must belong to this Code study")
    lineage=TechnicalAssignments(study,source)
    proof={};results={}
    for binding in seed_panel:
        fork=Path(binding["fork"]).resolve()
        if fork not in lineage.forks or not (lineage.selected(fork)/"result.json").exists():
            proof[str(fork)]={"reuse":False,"reason":"natural_score_unavailable"}
            continue
        p,r=verify_natural(lineage.selected(fork),binding,identity)
        proof[str(fork)]={**p,"original_assignment":str(source),"technical_retry":lineage.evidence(fork)}
        if r:
            results[str(fork)]=r
    return {"source_registration":str(source),"source_registration_sha256":file_sha256(source),"forks":proof},results
