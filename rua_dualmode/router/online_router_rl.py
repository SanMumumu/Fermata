"""Once an independently audited trigger passes, run fresh paired environment returns and router-only updates."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from rua_dualmode.libero.benchmark.libero_plus.config import require_permit, require_prefix, fingerprint
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.router.array_digest import digest
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import start_digest
from rua_dualmode.libero.state_forking.physical_policy import costed_return, feature_vector, fit_initial, probability, update


def read(p):return json.loads(p.read_text())


def actual_pair(item,folder,args,frozen):
    from rua_dualmode.libero.evaluation.lite_fork import main as execute
    fork=Path(item["fork"])
    before=read(fork/"fork.json")
    if fingerprint(before)!=(fork/"fork.sha256").read_text() or start_digest(before)!=item["state_hash"]:
        raise ValueError("Changed online start")

    if frozen.get("policy_family") == "code":
        from rua_dualmode.libero.evaluation.code_recovery_fork import main as code_fork
        from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
        from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary
        library = FrozenSkillLibrary.load(Path(frozen["library"])) if frozen.get("library") else None
        options = (["--library", frozen["library"]] if library else [])
        pair = {}
        for arm in (item["sampled_arm"], "A0" if item["sampled_arm"]=="A4" else "A4"):
            dest = folder/arm
            code_fork(["--fork",str(fork),"--rpc-url",args.url,"--permit",str(args.permit),"--arm",arm,
                       "--option-steps","128","--program-calls","16","--suffix-steps","16",
                       "--checkpoint",frozen["checkpoint"],"--out",str(dest),*options])
            branch = dest/arm
            pair[arm] = audit_program(branch,library)[0] if arm=="A4" else audit_arm(branch/"result.json")
        if (any(pair["A0"][key]!=pair["A4"][key] for key in ("state_hash","design_sha256","first_proposal_sha256",
                                                               "tick_budget","wall_budget_s","policy_instance"))
                or any(r["policy"] != frozen["identity"] for r in pair.values())
                or any(c["mode"]!="ACT" for c in pair["A0"]["policy_calls"])):
            raise ValueError("Online Code pair does not share one verified native OFT service/start/budget")
        return pair

    base=["--fork",str(fork),"--rpc-url",args.url,"--permit",str(args.permit),
          "--option-steps","128","--program-calls","16","--suffix-steps","16","--perception-mode",frozen["perception_mode"],"--exact-glass"]
    # The sampled action and its unchosen counterfactual are both freshly executed.
    # Critical: native and recovery both use the same frozen checkpoint server.
    d={}
    for arm in (item["sampled_arm"], "A0" if item["sampled_arm"]=="A4" else "A4"):
        branch=folder/arm
        opt="--act-checkpoint" if arm=="A0" else "--lite-checkpoint"
        execute([*base,"--arms",arm,opt,frozen["checkpoint"],"--out",str(branch)])
        d[arm]=audit_arm(branch/arm/"result.json")
    if any(d["A0"][k]!=d["A4"][k] for k in ("state_hash","design_sha256","first_proposal_sha256","tick_budget","wall_budget_s")):
        raise ValueError("Fresh online pair does not share a start")
    return d


def first_switch_video(study,folder,score,frozen):
    """Publish the first actually selected successful correction and the first lost native success."""
    if score["sampled_arm"]!="A4" or not score["option_ticks"]:
        return
    if score["broken_success"]:
        kind="first-harm"
    elif score["official_success"] and score["switch_with_physics"]:
        kind="first-success"
    else:
        return
    from rua_dualmode.libero.evaluation.build_mode_events import build, save, save_bundle
    from rua_dualmode.libero.evaluation.render_dual_mode_timeline import render
    from rua_dualmode.libero.evaluation.audit_timeline_video import audit

    base=study/"videos"/"learned_switching"/frozen["adapter_sha256"][:12]
    dest=base/kind
    if (dest/"index.json").exists():
        return
    branch=folder/"A4"/"A4"
    choice=folder/"choice-before-execution.json"
    bundle=build(branch)
    if bundle["state_hash"]!=score["state_hash"]:
        raise ValueError("Learning video was bound to another physical fork")
    event_path=dest/"mode-events.json"
    save_bundle(event_path,bundle)
    video=render(event_path,dest/"timeline.mp4")
    confirmation=audit(video);save(dest/"timeline.audit.json",confirmation)
    if not confirmation["passed"]:
        raise ValueError("Router switch timeline verification failed")
    save(dest/"index.json",dict(kind=kind,video=str(video),state_hash=score["state_hash"],
                                selected_before_rollout=str(choice),branch=str(branch),
                                selection_weights_sha256=score["weights_sha256"],split=score["split"],
                                counterfactual_native=str(folder/"A0"/"A0"/"result.json"),
                                measured=score))


def run(args):
    require_permit(args.permit,"fit");require_permit(args.permit,"fork");require_prefix("sim")
    from rua_dualmode.router.rl_trigger import validate_for_online
    code = read(args.trigger).get("schema") == "code-recovery-shared-g2-v1"
    if code:
        from rua_dualmode.router.code_recovery_router import validate, require_dispatch
        gate = validate(args.trigger)
        require_dispatch(gate,args.trigger,args.out)
    else:
        gate = validate_for_online(args.trigger)
    if not gate.get("triggered") or not gate.get("negative_states") or len(gate.get("positive_originals",[]))<3:
        raise ValueError("RL trigger has not passed")
    frozen=gate["frozen"]
    if file_sha256(Path(frozen["checkpoint"])/"adapter_model.safetensors")!=frozen["adapter_sha256"]:
        raise ValueError("Frozen policy changed")
    items=gate["paired_states"]
    train=[r for r in items if r["split"]=="train"]
    dev=[r for r in items if r["split"]=="dev"]
    if set(r["original"] for r in train)&set(r["original"] for r in dev) or not train or not dev:
        raise ValueError("No task disjoint train and dev data")
    args.out.mkdir(parents=True,exist_ok=False)
    from rua_dualmode.libero.evaluation.batch_policy import batch_policy
    if code and getattr(args,"serve_frozen_in_job",False):
        raise ValueError("Code already serves the audited checkpoint under its shared lease")
    checkpoint=Path(frozen["checkpoint"]) if getattr(args,"serve_frozen_in_job",False) else None
    with batch_policy(args.permit,args.out,checkpoint) as remote:
        if remote:args.url=remote[1]
        run_rounds(args,gate,items,train,dev)


def run_rounds(args,gate,items,train,dev):
    frozen=gate["frozen"]
    code = frozen.get("policy_family") == "code"
    if code:
        from rua_dualmode.router.code_recovery_router import reward
    study=Path(gate["inputs"]["study"] if code else gate["study"])
    rng=np.random.default_rng(21037)
    for row in items:
        fork=Path(row["fork"])
        archive=read(fork/"fork.json");ctx=archive["context"];spec=ctx["spec"]
        if (fingerprint(archive)!=(fork/"fork.sha256").read_text() or start_digest(archive)!=row["state_hash"]
                or row["original"]!=spec["suite"]+"/"+spec["original_task"]
                or split_for(spec["suite"],spec["original_task"])!=row["split"] or ctx["split"]!=row["split"]):
            raise ValueError("Router data does not belong to the registered task or physical boundary")
        with np.load(fork/"prior_decision_views.npz",allow_pickle=False) as past:
            if any(digest(past[k])!=v for k,v in archive["past_view_signatures"].items()):
                raise ValueError("Changed public history feeding the router")
        if digest(np.load(fork/"actions_before_boundary.npy",allow_pickle=False))!=archive["causal_history_sha256"]:
            raise ValueError("Changed actual action history feeding the router")
        row["features"]=feature_vector(fork,spec["registry_instruction"])

    w=fit_initial([v["features"] for v in train],[v["advantage"]>0 for v in train])
    np.save(args.out/"supervised-initialization.npy",w)
    with (args.out/"updates.jsonl").open("x",buffering=1) as updates, (args.out/"deployments.jsonl").open("x",buffering=1) as result:
        for round_id in range(args.rounds):
            for split,pool,n in (("train",train,args.train_per_round),("dev",dev,args.dev_per_round)):
                # On-policy data are recollected under the updated selector in every round.
                for j,idx in enumerate(rng.choice(len(pool),size=min(len(pool),n),replace=False)):
                    row=pool[int(idx)];x=row["features"];p=probability(w,x)
                    mode=bool(rng.random()<p) if split=="train" else p>=.5
                    folder=args.out/f"r{round_id:02d}-{split}-{j:03d}";folder.mkdir()
                    choice={"split":split,"original":row["original"],"state_hash":row["state_hash"],"fork":row["fork"],"sampled_arm":"A4" if mode else "A0",
                            "p_recovery":p,"weights_sha256":hashlib.sha256(w.tobytes()).hexdigest(),"round":round_id}
                    (folder/"choice-before-execution.json").write_text(json.dumps(choice,indent=2))
                    d=actual_pair(choice,folder,args,frozen)
                    rewards=({a:reward(v,d["A0"]) for a,v in d.items()} if code
                             else {a:costed_return(v) for a,v in d.items()})
                    taken=d[choice["sampled_arm"]]
                    score={**choice,"rewards":rewards,"official_success":taken["success"],"option_ticks":taken["option_ticks"],"suffix_ticks":taken["suffix_ticks"],
                           "rescued_failure":not d["A0"]["success"] and taken["success"],"broken_success":d["A0"]["success"] and not taken["success"],
                           "wall_s":taken["wall_s"],"switch_with_physics":mode and taken["option_ticks"]>0 and taken["suffix_ticks"]>0,
                           "cost_sensitivity":{str((lam,mu)):costed_return(taken,lam,mu) for lam,mu in [(0,0),(.05,.005),(.1,.01)]}}
                    if code:
                        score.update(mode="CODE_RECOVERY" if mode else "ACT",
                                     shared_reward=costed_return(taken), option_calls=taken["option_calls"],
                                     reward_contract=gate["code_router_reward"])
                    result.write(json.dumps(score,allow_nan=False)+"\n")
                    first_switch_video(study,folder,score,frozen)
                    if split=="train":
                        baseline=.5*(rewards["A0"]+rewards["A4"])
                        new=update(w,x,mode,rewards[choice["sampled_arm"]]-baseline)
                        updates.write(json.dumps({"round":round_id,"choice":str(folder),"before":choice["weights_sha256"],"after":hashlib.sha256(new.tobytes()).hexdigest(),
                                                  "gradient_step_norm":float(np.linalg.norm(new-w)),"reward":rewards[choice["sampled_arm"]]})+"\n")
                        w=new
                np.save(args.out/f"router-{round_id:02d}-{split}.npy",w)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trigger",type=Path,required=True);p.add_argument("--permit",type=Path,required=True)
    p.add_argument("--url","--rpc-url",dest="url",required=True);p.add_argument("--out",required=True,type=Path)
    p.add_argument("--rounds",type=int,default=3);p.add_argument("--train-per-round",type=int,default=8);p.add_argument("--dev-per-round",type=int,default=6)
    p.add_argument("--serve-frozen-in-job",action="store_true")
    run(p.parse_args())
