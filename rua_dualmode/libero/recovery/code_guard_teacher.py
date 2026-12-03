"""Replay one frozen C1 response and repair its observed entry guard on the same live branch."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

from rua_dualmode.libero.agent_harness.code_recovery.interpreter import ProgramSession
from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.agent_harness.physical_teacher import task_targets
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, require_permit
from rua_dualmode.libero.evaluation.code_recovery_pairs import audit_program
from rua_dualmode.libero.evaluation.code_recovery_policy import ProgramDecisions
from rua_dualmode.libero.evaluation.weights import file_sha256
from rua_dualmode.libero.state_forking.libero_plus import split_for
from rua_dualmode.libero.state_forking.lite import start_digest, write_json
from rua_dualmode.training.lite_admissions import lines, load

FAMILY = "recorded_C1_entry_and_live_guard_teacher_v1"
REPLAY = "recorded_Code-C1_response_replay"
REPAIR = "deterministic_live_named_open_guard_repair_v1"
GUARD = "Inspect the named target at the current tick"
RULE = "Visit the registered diagnostic panel in its original order. For distinct original tasks select up to three train and one dev with a genuine zero-step named-open entry refusal. Do not rank by task outcome."


def signature(instruction, proprio, actions, views):
    return fingerprint({"task":instruction,"proprio":np.asarray(proprio).tolist(),
                        "executed_actions":np.asarray(actions).tolist(),
                        "rgb": [hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for v in views]})


def saved_signature(folder, decision):
    views=[]
    for image in decision["images"]:
        with Image.open(folder/image) as frame:
            views.append(np.asarray(frame.convert("RGB")))
    return signature(decision["instruction"],decision["proprio"],decision["executed_actions"],views)


def witnessed_named_open(source, target, turns):
    if len(turns)!=1:
        return False
    t=turns[0]; rec=t["receipt"]
    if (rec["call"]!="correct" or rec["ok"] or rec["executed"] or rec["steps"]!=0 or rec["error"]!=GUARD):
        return False
    expected = ProgramSession(source,target=target).next_call()
    if expected is None or expected != t["program"]:
        return False
    name, args = parse_call(expected)
    return (name=="correct" and args["operation"]=="gripper" and args["target"]==target
            and args["parameters"]=={"command":"open"})


def repair(source, target, turns):
    if not witnessed_named_open(source,target,turns):
        return None
    return ("""def recover(target):
    sample = inspect(target)
    if not sample['ok']:
        return_act('target localization unavailable')
        return
    obj = sample['value']['target']
    robot = sample['value']['robot']
    force = robot['wrist_force_n']
    register = robot['commanded_open_fraction']
    if not obj['valid'] or obj['name'] != target or force is None or force >= 18:
        return_act('target or wrist load unsuitable')
        return
    if register is None or register <= 0.8 or robot['gripper_open_fraction'] >= 0.35:
        return_act('no pending opening at this target')
        return
    move = correct('gripper', target=target, parameters={'command':'open'}, max_steps=44)
    if move['steps'] > 0:
        checked = verify(target, expected_effect='jaw contact or release')
        if checked['ok'] and checked['value']['gripper_open_delta'] >= 0.08:
            return_act('measured jaw opening')
            return
    return_act('no verified local opening')
""",target)


def register(study,enrollment,checkpoint,out):
    ck = load(checkpoint/"code_recovery.json"); selected=[]; used=set(); counts=Counter()
    if ck["variant"]!="Code-C1" or file_sha256(checkpoint/"adapter_model.safetensors")!=ck["adapter_sha256"]:
        raise ValueError("Expected the genuine frozen C1 checkpoint")
    for item in load(enrollment):
        fork=Path(item["fork"]).resolve();meta=load(fork/"fork.json");spec=meta["context"]["spec"]
        task=(spec["suite"],spec["original_task"]);part=meta["context"]["split"]
        if split_for(*task)!=part or part not in ("train","dev"):
            raise ValueError("Not a development diagnosis fork")
        arm=study/"causal_pairs/Code-C1-first"/f"{spec['suite']}-{spec['instance_id']}-{meta['step']}"/"A4"
        r,_=audit_program(arm)
        a,=lines(arm/"code_attempts.jsonl"); first=lines(arm/"option_events.jsonl")[0]
        decision=lines(arm/"lite_decisions.jsonl")[0]
        if a["source_model"]!=ck["adapter_sha256"] or r["state_hash"]!=start_digest(meta) or Path(r["fork"]).resolve()!=fork:
            raise ValueError("Unmatched model or original fork")
        target=task_targets(decision["instruction"])[0][0]
        if decision["turns"] or a["first_turn"]!=0 or not witnessed_named_open(a["source"],target,[first]):
            continue
        if task in used or counts[part]>=(3 if part=="train" else 1):
            continue
        selected.append(dict(fork=str(fork),state_hash=r["state_hash"],first_proposal_sha256=r["first_proposal_sha256"],
            design_sha256=r["design_sha256"],split=part,original_task=task[1],selection_rule=RULE,origin_arm=str(arm.resolve()),
            origin_request_id=a["request_id"],origin_model=a["source_model"],source_file=str((arm/a["source_file"]).resolve()),
            source_sha256=a["code_sha256"],request_sha256=saved_signature(arm,decision),target=target,
            original_attempt_log_sha256=file_sha256(arm/"code_attempts.jsonl"),
            original_tool_log_sha256=file_sha256(arm/"option_events.jsonl")))
        counts[part]+=1;used.add(task)
    if not selected or len({r["request_sha256"] for r in selected})!=len(selected):
        raise ValueError("No eligible or uniquely identifiable decision")
    write_json(out,selected)
    return selected


def read_source(binding):
    path=Path(binding["source_file"]); arm=Path(binding["origin_arm"])
    if (not path.resolve().is_relative_to(arm.resolve()) or file_sha256(path)!=binding["source_sha256"]
            or file_sha256(arm/"code_attempts.jsonl")!=binding["original_attempt_log_sha256"]
            or file_sha256(arm/"option_events.jsonl")!=binding["original_tool_log_sha256"]):
        raise ValueError("Original model response or guard log changed")
    return path.read_text()


class GuardRepairTeacher(ProgramDecisions):
    def __init__(self, room, registration):
        super().__init__(room,"Program-Teacher")
        self.registration=registration
        self.binding=None
        (self.directory/"code_sources").mkdir(exist_ok=True)
        self._save()

    def _save(self):
        # sample_kind is the common transport slot. Attribute archival source
        # separately so this slot cannot be reported as a fresh inference.
        if self.attempts:
            self.attempts[0].update(program_origin=REPLAY, fresh_model_generation=False,
                                    archived_request_id=self.binding["origin_request_id"],
                                    archived_checkpoint_sha256=self.binding["origin_model"])
            if len(self.attempts)>1:
                self.attempts[1].update(program_origin=REPAIR, fresh_model_generation=False)
        super()._save()

    def _generate(self, obs, actions, turns):
        if not self.attempts:
            key=signature(obs.instruction,obs.proprio,actions,obs.tool_views())
            candidates=[r for r in self.registration if r["request_sha256"]==key]
            if len(candidates)>1 or turns:
                raise ValueError("Ambiguous replay enrollment or non-entry history")
            self.binding=candidates[0] if candidates else None
            write_json(self.directory/"guard_replay.json",dict(public_request_sha256=key,
                       status="public_input_exact" if candidates else "public_input_unmatched",binding=self.binding))
            if not candidates:
                return None,REPLAY,None
            return (read_source(self.binding),self.binding["target"]),REPLAY,None
        return repair(self.attempts[0]["source"],self.binding["target"],turns),REPAIR,None


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","enrollment","checkpoint","out","permit"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    require_permit(args.permit,"fork")
    if args.out.exists():
        raise FileExistsError(args.out)
    rows=register(args.study,args.enrollment,args.checkpoint,args.out)
    print(dict(Counter(r["split"] for r in rows)))
