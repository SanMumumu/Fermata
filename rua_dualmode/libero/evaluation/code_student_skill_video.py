"""Render and independently audit deterministic reuse of a frozen student-generated function."""
import argparse
from pathlib import Path
import re

from rua_dualmode.libero.agent_harness.code_recovery.skill_registry import FrozenSkillLibrary, _effects
from rua_dualmode.libero.evaluation.causal_physical_recovery import read, require
from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program, records
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.recovery.code_admissions import verify_skill_choice
from rua_dualmode.training.code_recovery_dataset import load_release


def bindings(branch,attempt_file):
    rule_file=branch/"skill_teacher_rule.json"
    if not rule_file.is_file() or attempt_file is None:
        return {}
    rule=read(rule_file)
    room=attempt_file.resolve().parent
    queue=room.parents[1]
    marker=next(p for p in (queue/"teacher.done",queue/"teacher.failed",queue/"teacher.active") if p.is_file())
    config=read(marker)["skill_teacher"]
    require(config["rule"]==rule,"Different registered selector")
    libfile=Path(config["library"])
    manifest=read(libfile)
    skills={s["name"]:s for s in manifest["skills"]}
    attempts=records(attempt_file)
    aliases={c["skill"] for a in attempts for c in a["skill_calls"]}
    students=sorted(n for n in aliases if re.fullmatch(r"[a-f0-9]{64}",skills[n]["source_model"]))
    if not students:
        return {}
    library=FrozenSkillLibrary.load(libfile,expected_digest=rule["library_digest"])
    result,_=audit_program(branch,library)
    group=result["suite"]+"/"+result["original_task"]
    study=libfile.parents[2]
    project=Path(read(study/"receipts/authorization.json")["worktree"])
    bank_groups=set()
    for name in manifest["arms"]:
        r=read(Path(name)/"result.json")
        bank_groups.add(r["suite"]+"/"+r["original_task"])
    decisions=records(branch/"lite_decisions.jsonl")
    for i,a in enumerate(attempts):
        verify_skill_choice(room,library,attempts,i,decisions[a["first_turn"]])
    data={}
    for alias in students:
        skill=skills[alias]
        # Recover the exact response from the first recorded validating arm.
        e=next(v for v in skill["evidence"] if skill["validated_effect"] in v["effects"])
        source_arm=Path(e["arm"])
        r,_=audit_program(source_arm)
        a=records(source_arm/"code_attempts.jsonl")[e["attempt"]]
        request,=(q for q in r["policy_calls"] if q["id"]==a["request_id"])
        ck=Path(r["policy"]["adapter"])
        require(request["mode"]=="CODE" and request["ok"] and request["raw_program"]==a["source"]==skill["source"]
                and a["source_model"]==skill["source_model"]==r["policy"]["adapter_sha256"]==file_sha256(ck/"adapter_model.safetensors")
                and file_sha256(source_arm/a["source_file"])==a["code_sha256"]==skill["code_sha256"],"Unbound student callee")
        cfg=read(ck.parent/"config.json")
        release=(project/Path(cfg["data"])).resolve(strict=True)
        require(file_sha256(release/"manifest.json")==read(ck/"code_recovery.json")["manifest_sha256"]==cfg["manifest_sha256"],
                "Different source-model SFT release")
        tr,dev,_=load_release(release,cfg["variant"],template_matched=cfg["template_matched"])
        trained={v["suite"]+"/"+v["original_task"] for v in tr}
        require(trained==set(cfg["train_groups"]),"Training task census changed")
        data[alias]=dict(source_checkpoint=ck.parent.name,source_model=r["policy"]["adapter_variant"],
                         adapter_sha256=skill["source_model"],code_sha256=skill["code_sha256"],source_file=str(source_arm/a["source_file"]),
                         source_arm=str(source_arm),source_request_id=a["request_id"],library_contract_sha256=library.digest,
                         library_file_sha256=file_sha256(libfile),selector=rule["version"],validated_effect=skill["validated_effect"],
                         task_group=group,absent_from_code_sft_train=group not in trained,
                         absent_from_code_sft_dev=group not in {v["suite"]+"/"+v["original_task"] for v in dev},
                         absent_from_library_construction=group not in bank_groups,training_groups=sorted(trained),
                         library_groups=sorted(bank_groups),release_manifest_sha256=cfg["manifest_sha256"])
    return data


def render_case(branch,out):
    from rua_dualmode.libero.evaluation.build_mode_events import build, save, save_bundle
    from rua_dualmode.libero.evaluation.render_dual_mode_timeline import render
    from rua_dualmode.libero.evaluation.audit_timeline_video import audit
    branch,out=branch.resolve(),out.resolve()
    doc=build(branch)
    bindings=doc["student_skill_sources"]
    events=out/"timeline.json"
    save_bundle(events,doc)
    video=out/"episode.mp4"
    render(events,video)
    qa=audit(video)
    require(qa["passed"],"Frame audit failed")
    save(video.with_suffix(".audit.json"),qa)
    raw=records(branch/"option_events.jsonl")
    attempts=records(branch/"code_attempts.jsonl")
    checks=[]
    for alias,bound in bindings.items():
        turns=[q["turn"] for a in attempts for q in a["skill_calls"] if q["skill"]==alias]
        tools=[raw[t] for t in turns]
        display=[e for e in doc["events"] if e["event_type"]=="tool_execution" and (e.get("code") or {}).get("skill")==alias]
        require([e["turn"] for e in display]==turns and all(e["receipt"]==r["receipt"] for e,r in zip(display,tools)),
                "Displayed skill call does not match the real receipt")
        source=events.with_suffix(".sources")/f"{alias}-{bound['code_sha256']}.py"
        require(file_sha256(source)==file_sha256(Path(bound["source_file"]))==bound["code_sha256"],"Changed exported callee")
        checks.append({**bound,"alias":alias,"original_source":bound["source_file"],"source_file":str(source),
                       "tool_turns":turns,"actual_steps":sum(t["receipt"]["steps"] for t in tools),
                       "effects":sorted(_effects(tools)),"aperture_deltas":[t["receipt"]["value"]["gripper_open_delta"]
                       for t in tools if t["receipt"]["call"]=="verify" and t["receipt"]["ok"]]})
    save(video.with_suffix(".skill-audit.json"),dict(video_sha256=qa["video_sha256"],frames_checked=qa["frames_checked"],
         skills=checks,selector="deterministic_public_skill_teacher_v1",selector_attempts=len(attempts),
         local_steps=doc["return_tick"]-doc["handoff_tick"],native_suffix_steps=doc["final_tick"]-doc["return_tick"],
         official_final_success=doc["official_success"],clock=doc["clock"]))
    return video


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--branch",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    print(render_case(a.branch,a.out))
