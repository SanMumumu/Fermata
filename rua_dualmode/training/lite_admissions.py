"""Release causal S2/S3 rows from executed teachers; keep every enrolled attempt in the audit."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np

from rua_dualmode.libero.agent_harness.lite_recovery import parse_call
from rua_dualmode.libero.benchmark.libero_plus.config import fingerprint, require_permit
from rua_dualmode.libero.evaluation.lite_pairs import audit_arm
from rua_dualmode.libero.state_forking.libero_plus import split_for

CONTROL_ARMS = ("A0", "A1", "A2")
TEACHER_KINDS = {"A3":"verified_geometry", "TA":"interactive_codex"}
SEED = "lite-admissions-v1"
ALIGN_M = .005
JAW_CHANGE = .10


def load(path):
    return json.loads(path.read_text())


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def public_tool_log(folder, events):
    path = folder / "tool_calls.jsonl"
    if path.is_file():
        return lines(path)
    # A literal return or parse rejection is handled entirely by the Lite host.
    if all(e["receipt"]["call"] in (None, "return_act") and e["tick"] == e["after_tick"] for e in events):
        return []
    raise FileNotFoundError(f"Missing low-level public tool receipts at {folder}")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.sha256(stream.read()).hexdigest()


def write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, sort_keys=True) + "\n")


def association(value):
    dx = value.get("target_delta_m")
    resolution = value.get("object_motion_resolution_m")
    if (value.get("correspondence") == "supported" and dx is not None and resolution is not None
            and np.linalg.norm(dx) > resolution):
        return np.asarray(dx, dtype=float), float(resolution)
    return None


def confirmed_budget_stop(event, raw, steps_available):
    """Only an inherited control-step boundary may explain a partial Cartesian dose."""
    _, args = parse_call(event["program"])
    if raw is None or args["operation"] not in {"delta","pose"}:
        return False
    v = raw.get("value") or {}
    force = v.get("force_guard") or {}
    substeps = v.get("substep_force_monitor") or {}
    steps = event["receipt"]["steps"]
    return (steps == min(args["max_steps"] or 32, steps_available) == v.get("control_steps")
            and raw["before_tick"] == event["tick"] and raw["after_tick"] == event["after_tick"]
            and v.get("execution_stop",{}).get("reason") == "inherited_motion_guard"
            and force.get("sensor_available") and force.get("triggered_comparisons") == []
            and substeps.get("sample_count",0) > 0 and substeps.get("trigger") is None
            and v.get("public_state_change",{}).get("commanded_change_observed"))


def confirmed_effect(event, before, following, raw=None, steps_available=0, prior_obstruction=False):
    """A tool status and an actual task relevant direction must agree; no outcome is an input."""
    receipt = event["receipt"]
    if not receipt["executed"] or receipt["steps"] < 1:
        return None
    partial = not receipt["ok"]
    if partial and not confirmed_budget_stop(event,raw,steps_available):
        return None
    _, args = parse_call(event["program"])
    rec = receipt["value"]
    after_robot = rec.get("robot") or {}
    before_robot = before.get("robot") or {}
    target = before.get("target") or {}
    target_name = args["target"]
    if not target.get("valid") or (target_name is not None and target_name != target.get("name")):
        return None
    before_xyz = before_robot.get("eef_position_m")
    after_xyz = after_robot.get("eef_position_m")
    if before_xyz is None or after_xyz is None:
        return None
    motion = np.asarray(after_xyz) - before_xyz
    pos = target.get("center_m") or target.get("position_m")
    if pos is None:
        return None
    gap = np.asarray(pos) - before_xyz
    if args["operation"] == "gripper":
        cmd = args["parameters"]["command"]
        aperture = after_robot["gripper_open_fraction"] - before_robot["gripper_open_fraction"]
        if cmd == "open" and aperture >= JAW_CHANGE and before_robot["gripper_open_fraction"] < .5:
            return "open_response"
        if cmd == "close" and aperture <= -JAW_CHANGE and np.linalg.norm(gap) <= .075:
            return "close_near_target"
        force0, force1 = before_robot.get("wrist_force_n"), after_robot.get("wrist_force_n")
        if cmd == "release" and force0 is not None and force1 is not None and force0 - force1 > 1 and aperture > 0:
            return "measured_unload"
        return None
    direction = np.asarray(args["parameters"]["xyz"], dtype=float)
    if args["operation"] == "pose":
        direction -= before_xyz
    if np.linalg.norm(direction) <= 1e-6:
        return None
    directed = float(np.dot(motion, direction) / np.linalg.norm(direction))
    if prior_obstruction and following.get("expected_effect") == "vertical clearance" and raw:
        measured_after = following.get("target") or {}
        post = measured_after.get("center_m") or measured_after.get("position_m")
        source = raw["value"]
        tolerance = source.get("position_tolerance_m")
        if (measured_after.get("valid") and target.get("name") == measured_after.get("name") and post is not None
                and source.get("endpoint_reached") and tolerance is not None
                and source["position_residual_m"] <= tolerance and direction[2] >= .010
                and np.linalg.norm(direction[:2]) <= .003 and np.linalg.norm(motion[:2]) <= .006
                and motion[2] >= .010 and np.linalg.norm(np.asarray(post) - pos) <= .008
                and (after_xyz[2] - post[2]) - (before_xyz[2] - pos[2]) >= .010):
            return "post_refusal_measured_vertical_clearance"
    tracked = association(following)
    if tracked is not None and directed >= ALIGN_M:
        object_delta, resolution = tracked
        if object_delta[2] > max(.012, resolution) and motion[2] > ALIGN_M and np.linalg.norm(gap) <= .075:
            return "tracked_lift_near_eef"
        goal = before.get("goal") or {}
        goal_pos = goal.get("center_m") or goal.get("position_m")
        if goal.get("valid") and goal_pos is not None:
            to_goal = np.asarray(goal_pos) - pos
            if np.linalg.norm(to_goal) - np.linalg.norm(to_goal - object_delta) > resolution:
                return "tracked_approach_to_goal"
    same_target_gain = float(np.linalg.norm(gap) - np.linalg.norm(gap - motion))
    if directed >= ALIGN_M and same_target_gain >= ALIGN_M:
        if partial:
            # Compare independently re-localized public points before and after.
            # This verifies approach to the same named region, not object identity or grasp.
            after_target = following.get("target") or {}
            measured_after = after_target.get("center_m") or after_target.get("position_m")
            if (not after_target.get("valid") or after_target.get("name") != target.get("name")
                    or measured_after is None):
                return None
            measured_gain = np.linalg.norm(gap) - np.linalg.norm(np.asarray(measured_after) - after_xyz)
            if measured_gain < ALIGN_M or np.linalg.norm(np.asarray(measured_after) - pos) > max(.008,.4*directed):
                return None
            return "dose_limited_public_alignment"
        return "approach_to_last_public_measurement"
    return None


def label_quality(events, raw_motion):
    labels = {}
    effects = {}
    contacts = 0
    verified = 0
    correct_indices = []
    for i, event in enumerate(events):
        receipt = event["receipt"]
        if receipt["call"] != "correct":
            continue
        correct_indices.append(i)
        previous = events[i-1]["receipt"]["value"] if i else {}
        # Feedback-only retries may follow a rejection receipt with no target. A
        # measurement at the same clock tick is still contemporaneous.
        if not previous.get("target"):
            for earlier in reversed(events[:i]):
                if earlier["after_tick"] != event["tick"]:
                    break
                if earlier["receipt"]["value"].get("target"):
                    previous = {**earlier["receipt"]["value"], "robot":previous.get("robot", earlier["receipt"]["value"].get("robot"))}
                    break
        following = {}
        if i+1 < len(events):
            next_event = events[i+1]
            if next_event["receipt"]["call"] == "verify" and next_event["receipt"]["ok"]:
                following = next_event["receipt"]["value"]
        tracked = association(following)
        if tracked is not None:
            verified += 1
        before_remaining = receipt["remaining_steps"] + receipt["steps"]
        raw = raw_motion.get((event["tick"], event["after_tick"]))
        prev_receipt = events[i-1]["receipt"] if i else {}
        rejected_path = (prev_receipt.get("call")=="correct" and not prev_receipt["executed"]
                         and not prev_receipt["ok"] and "Motion check:" in str(prev_receipt.get("error")))
        effect = confirmed_effect(event, previous, following, raw, before_remaining, rejected_path)
        if effect:
            effects[i] = effect
            contacts += int(effect in {"tracked_lift_near_eef", "tracked_approach_to_goal"})
            labels[i] = "correct/" + effect
    for i, event in enumerate(events):
        r = event["receipt"]
        if not r["ok"] or not r["call"] or r["call"] == "correct":
            continue
        if r["call"] == "inspect" and r["value"].get("target",{}).get("valid") and effects:
            labels[i] = "ground"
        if r["call"] == "verify" and i and events[i-1]["receipt"]["executed"]:
            labels[i] = "verify_after_motion"
        if r["call"] == "return_act" and not r["executed"]:
            labels[i] = "handoff"
    return labels, effects, contacts, verified, correct_indices


def audit_observations(folder, result, decisions, events):
    """Check each pre-action proprio, the archived entry pixels, and repeated no-motion views."""
    from PIL import Image
    tick0=result["tick"]
    tick_states={r["tick"]:r["proprio"] for r in lines(folder/"ticks.jsonl")}
    last_tick=None
    previous_images=None
    with np.load(Path(result["fork"])/"public.npz",allow_pickle=False) as snapshot:
        tick_states[tick0]=snapshot["proprio"]
        for row, event in zip(decisions,events):
            tick=event["tick"]
            if not np.array_equal(row["proprio"],tick_states[tick]):
                raise ValueError("Decision proprio differs from pre-action time")
            images=[]
            for name,path in zip(("agentview","wrist"),row["images"]):
                public=(folder/path).resolve()
                if not public.is_relative_to((folder/"public").resolve()):
                    raise ValueError("Expected public observation directory")
                with Image.open(public) as image:
                    frame=np.asarray(image)
                if (frame.shape!=(256,256,3) or frame.dtype!=np.uint8
                        or tick==tick0 and not np.array_equal(frame,snapshot[name][:,::-1])):
                    raise ValueError("Decision camera differs from public fork view")
                images.append(hashlib.sha256(frame).hexdigest())
            if tick==last_tick and images!=previous_images:
                raise ValueError("Decision-time pixels changed at the same physical tick")
            last_tick,previous_images=tick,images


def audit_session(folder, decisions):
    log=lines(folder/"session_teacher.jsonl")
    if len(log)!=len(decisions):
        raise ValueError("Incomplete interactive teacher decisions")
    required={"api","task","proprio","images_sha256","turns","executed_actions"}
    for row, rec in zip(decisions,log):
        request=Path(rec["request"])
        response=Path(rec["decision"])
        data=load(request)
        actual_id=data.pop("id")
        expected=load(response)
        if (set(data)!=required or expected!={"id":actual_id,"program":row["program"]}
                or actual_id!=fingerprint(data) or rec["id"]!=actual_id
                or digest(response)!=rec["decision_sha256"] or row["turn"]!=rec["turn"]
                or row["instruction"]!=data["task"] or row["proprio"]!=data["proprio"]
                or row["executed_actions"]!=data["executed_actions"] or row["turns"]!=data["turns"]):
            raise ValueError("Interactive teacher public request/response differs from recorded decision")
        expected_images={name:digest(folder/im) for name,im in zip(("front.png","wrist.png"),row["images"])}
        if expected_images!=data["images_sha256"] or any(digest(request.parent/k)!=v for k,v in expected_images.items()):
            raise ValueError("Interactive teacher and student reached different camera images")
    return digest(folder/"session_teacher.jsonl")


def key(row):
    return (row["state_hash"], row["design_sha256"], row["first_proposal_sha256"],
            row["tick_budget"], row["wall_budget_s"])


def pick_groups(candidates, cap):
    by_task = defaultdict(list)
    for a in candidates:
        by_task[a["original_task"]].append(a)
    for values in by_task.values():
        values.sort(key=lambda a: fingerprint([SEED, a["instance"], a["state_hash"]]))
    tasks = sorted(by_task, key=lambda task: fingerprint([SEED, task]))
    return [by_task[t][n] for n in range(max(map(len, by_task.values()), default=0))
            for t in tasks if len(by_task[t]) > n][:cap]


def select(attempts, max_per_task, paired_quality=False):
    by_episode = defaultdict(list)
    for a in attempts:
        if a["status"] == "valid":
            by_episode[a["instance"]].append(a)
    candidates = []
    for group in by_episode.values():
        if paired_quality:
            # Only actual, strictly paired native successes can supply a direct ACT
            # demonstration. A locally plausible move that broke that success is
            # retained in the ledger, but cannot supply a positive training label.
            allowed = []
            abstentions = []
            for a in group:
                native_ok = a["controls"].get("A0", {}).get("outcomes") == [True]
                if native_ok and not a["success"]:
                    a["exclusion"] = "broke_paired_native_success"
                    continue
                if (native_ok and a["success"] and a["option_ticks"] == 0
                        and a["labels"].get(0) == "handoff"):
                    a["verified_direct_act"] = True
                    abstentions.append(a)
                allowed.append(a)
            group = abstentions or allowed
            if not group:
                continue
        # Admission is explicitly demonstration selection, never a success-rate denominator.
        # Reward is excluded from ordering. Treat identifier and budget ties deterministically.
        def rank(a):
            return (-int(a["confirmed_grasp_or_goal_progress"] > 0), -len(a["effects"]),
                    -int(any(v.startswith("verify") for v in a["labels"].values())),
                    abs(a["budget"]-64), fingerprint([SEED, a["state_hash"], a["batch"], a["path"]]))
        candidates.append(min(group,key=rank))
    keep = []
    for split in ("train","dev"):
        positives = defaultdict(list)
        negative = []
        for a in candidates:
            if a["split"] != split:
                continue
            if a["effects"]:
                positives[a["original_task"]].append(a)
            elif a["labels"] and (a["controls"].get("A0", {}).get("outcomes") != [True] or a["success"]):
                negative.append(a)
        positive = [a for pool in positives.values() for a in pick_groups(pool,max_per_task)]
        keep += positive
        # Bound failure-receipt / handoff examples even when no trusted motion exists.
        cap = max(2, math.ceil(len(positive)/2))
        direct = [a for a in negative if paired_quality and a.get("verified_direct_act")]
        keep += pick_groups(direct, cap)
        keep += pick_groups([a for a in negative if a not in direct], max(0, cap - len(direct)))
    return keep


def describe(attempts):
    valid = [a for a in attempts if a["status"] == "valid"]
    attempts_with_motion = [a for a in valid if a["option_ticks"]]
    paired = [a for a in valid if all(len(a["controls"].get(k,{}).get("outcomes",[])) == 1 for k in CONTROL_ARMS)]
    return dict(attempts=len(attempts), status=dict(Counter(a["status"] for a in attempts)),
        completed_attempts=len(valid), independent_instances=len({a["instance"] for a in valid}),
        independent_states=len({a["state_hash"] for a in valid}), original_tasks=len({a["original_task"] for a in valid}),
        categories=dict(Counter(a["category"] for a in valid)), stages=dict(Counter(a["stage"] for a in valid)),
        attempts_with_motion=len(attempts_with_motion), correct_requests=sum(a["correct_requests"] for a in valid),
        executed_correct_requests=sum(a["executed_correct_requests"] for a in valid),
        inspection_calls=sum(a["inspection_calls"] for a in valid), valid_localizations=sum(a["valid_localizations"] for a in valid),
        attempts_with_admissible_motion=sum(bool(a["effects"]) for a in valid),
        tracked_object_motion_calls=sum(a["resolved_object_motion"] for a in valid),
        confirmed_grasp_or_goal_progress_calls=sum(a["confirmed_grasp_or_goal_progress"] for a in valid),
        official_successes=sum(a["success"] for a in valid), complete_matched_controls=len(paired),
        matched_controls_successes={k:sum(a["controls"][k]["outcomes"]==[True] for a in paired) for k in CONTROL_ARMS},
        matched_teacher_successes=sum(a["success"] for a in paired),
        teacher_only_success_with_steps=sum(a["success"] and a["option_ticks"]>0 and
            all(a["controls"][k]["outcomes"]==[False] for k in CONTROL_ARMS) for a in paired))


def export(study, out, batches, max_per_task, additional=(), paired_quality=False):
    cohort_path = study/"cohort.json"
    enrolled = {}
    cohorts = {}
    for source in (cohort_path, *additional):
        cohorts[str(source.resolve())] = digest(source)
        for candidate in load(source)["selected"]:
            if candidate["instance"] in enrolled:
                raise ValueError(f"Overlapping episode in enrollment {source}: {candidate['instance']}")
            if (candidate["split"] not in ("train","dev")
                    or split_for(candidate["suite"],candidate["base_task"]) != candidate["split"]):
                raise ValueError(f"Ineligible task group in enrollment {source}")
            enrolled[candidate["instance"]] = candidate
    queue = study/"queues"
    plans = {p.stem:p for p in sorted(queue.glob("*.json"))}
    if batches and not set(batches) <= plans.keys():
        raise ValueError("Unknown batch in requested freeze")
    selected = set(batches) if batches else set(plans)
    attempts, controls = [], defaultdict(lambda:defaultdict(list))
    missing_controls = []
    for batch, plan_file in plans.items():
        plan = load(plan_file)
        for case in plan:
            fork = Path(case["fork"])
            # Public enrollment path, before touching a trace, official outcome or snapshot.
            instance = fork.parents[2].name+"/"+fork.parents[1].name
            if instance not in enrolled:
                continue
            enrollment = enrolled[instance]
            if split_for(enrollment["suite"],enrollment["base_task"]) != enrollment["split"]:
                raise ValueError("Inconsistent original task enrollment")
            arm_args = case["args"]
            arm_start = arm_args.index("--arms")+1
            arm_list = []
            for word in arm_args[arm_start:]:
                if word.startswith("--"):
                    break
                arm_list.append(word)
            branch = study/"forks"/batch/case["name"]
            for arm in arm_list:
                if arm not in CONTROL_ARMS and not (arm in TEACHER_KINDS and batch in selected):
                    continue
                f = branch/arm/"result.json"
                info = {"batch":batch, "instance":instance, "arm":arm,"path":str(f)}
                if not f.is_file():
                    error = f.parent/"interrupted.json"
                    if error.is_file():
                        info.update(status="interrupted",error=load(error).get("error"))
                    else:
                        info["status"] = "unfinished" if f.parent.is_dir() else "queued"
                else:
                    try:
                        r = audit_arm(f)
                        if (r["arm"] != arm or r["instance"] != instance or r["split"] != enrollment["split"]
                                or r["original_task"] != enrollment["base_task"] or Path(r["fork"]).resolve() != fork.resolve()):
                            raise ValueError("Trial differs from original enrollment")
                    except (ValueError, KeyError, OSError) as exc:
                        info.update(status="invalid",error=repr(exc))
                    else:
                        info.update(status="valid",success=r["success"],state_hash=r["state_hash"],
                                    option_ticks=r["option_ticks"], key=key(r), result_sha256=digest(f))
                        if arm in CONTROL_ARMS:
                            info["requested_hold_steps"] = r["requested_hold_steps"]
                            controls[key(r)][arm].append(info)
                        else:
                            events = lines(f.parent/"option_events.jsonl")
                            decisions = lines(f.parent/"lite_decisions.jsonl") if events else []
                            audit_observations(f.parent,r,decisions,events)
                            raw_motion = {(t["before_tick"],t["after_tick"]):t
                                          for t in public_tool_log(f.parent, events)
                                          if t["name"] in {"move_to","release"} and t["after_tick"]>t["before_tick"]}
                            labels, effects, contacts, verified, corrections = label_quality(events,raw_motion)
                            inspects = [e for e in events if e["receipt"]["call"]=="inspect"]
                            if not r["teacher"] or not r["teacher"].get("sha256") or r["teacher"].get("kind") != TEACHER_KINDS[arm]:
                                raise ValueError("Mismatch between arm and recorded teacher provenance")
                            if arm=="TA":
                                info["source_exchanges_sha256"]=audit_session(f.parent,decisions)
                            info.update(teacher=r["teacher"],tick=r["tick"],suite=r["suite"],
                                original_task=r["original_task"],split=r["split"], stage=r["stage"],category=r["perturbation"],
                                budget=load(f.parent/"design.json")["option_steps"],labels=labels,effects=effects,
                                correct_requests=len(corrections),
                                executed_correct_requests=sum(events[i]["receipt"]["executed"] for i in corrections),
                                resolved_object_motion=verified,confirmed_grasp_or_goal_progress=contacts,
                                inspection_calls=len(inspects),
                                valid_localizations=sum(bool(e["receipt"]["value"].get("target",{}).get("valid")) for e in inspects))
                if arm in TEACHER_KINDS:
                    attempts.append(info)
                elif info["status"]!="valid":
                    missing_controls.append(info)
    for a in attempts:
        if a["status"] != "valid":
            continue
        a["controls"] = {}
        for arm, peers in controls[a["key"]].items():
            # Keep short-duration holds in the ledger but report the full-budget cheap baseline independently.
            canonical = [p for p in peers if arm != "A1" or p["requested_hold_steps"] is None]
            a["controls"][arm]={"outcomes": sorted({p["success"] for p in canonical}), "runs":peers}
    keep=select(attempts,max_per_task,paired_quality)
    by_split=defaultdict(list)
    for a in keep:
        folder=Path(a["path"]).parent
        raw=lines(folder/"lite_decisions.jsonl")
        if not a["effects"]:
            # One negative decision per selected episode, prioritizing a meaningful verification after motion.
            eligible = sorted(a["labels"], key=lambda i:(a["labels"][i]!="verify_after_motion", i))[:1]
        else:
            eligible = sorted(a["labels"])
        a["exported_turns"]=eligible
        for i in eligible:
            decision=raw[i]
            images=[(folder/path).resolve() for path in decision["images"]]
            if not all(p.is_relative_to((folder/"public").resolve()) for p in images):
                raise ValueError("Expected the two recorded public decision cameras")
            # Only build_chat's documented public fields reach the model. Outcomes remain in this ledger.
            by_split[a["split"]].append({**decision, "images":list(map(str,images)), "suite":a["suite"],
               "original_task":a["original_task"],"state_id":a["state_hash"],"split":a["split"]})
            a.setdefault("image_sha256",{})[i] = [digest(p) for p in images]
        a["decisions_sha256"]=digest(folder/"lite_decisions.jsonl")
        a["events_sha256"]=digest(folder/"option_events.jsonl")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    release = {
        "source":"S2/S3 executed teachers on registered original-task disjoint Plus forks",
        "cohort_sha256":digest(cohort_path), "cohorts_sha256":cohorts, "batches":sorted(selected),
        "source_filter":"Only train/dev identities from cohort.selected; no sealed-test input.",
        "quality":{"paired_native_harm_filter":paired_quality,"eef_min_directed_approach_m":ALIGN_M,"jaw_min_fraction":JAW_CHANGE,
            "motion":"Successful nonzero correct plus a measured response, or a fully consumed Cartesian dose with source-level inherited budget stop, clean force monitoring, and two consistent re-localizations that confirm approach or a measured vertical clearance after a rejected path. Clearance requires the underlying endpoint within its own tolerance and at least 10 mm additional measured vertical separation. The original receipt and unreached endpoint are retained. Other refusals stay in the audit.",
            "episode":"At most one attempt per official episode, ranked by measured local effects, then nominal 64-tick cap and seeded tie break without official reward.",
            "negative":"At most one verify or explicit handoff per negative episode; target at most half as many negative episodes as positive episodes, with two diagnosis examples if sparse.",
            "max_positive_episodes_per_task":max_per_task},
        "all_attempts":describe(attempts),
        "per_teacher_kind":{k:describe([a for a in attempts if a["arm"]==arm]) for arm,k in TEACHER_KINDS.items()},
        "per_teacher":{tag:describe([a for a in attempts if a.get("teacher",{}).get("sha256")==tag])
                      for tag in sorted({a["teacher"]["sha256"] for a in attempts if a.get("teacher")})},
        "chosen_physical_episodes":{s:sum(a["split"]==s and bool(a["effects"]) for a in keep) for s in ("train","dev")},
        "admitted":{s:dict(Counter(a["labels"][i] for a in keep if a["split"]==s for i in a["exported_turns"])) for s in ("train","dev")},
        "groups":{s:dict(Counter(a["suite"]+"/"+a["original_task"] for a in keep if a["split"]==s)) for s in ("train","dev")},
        "incomplete_control_attempts":missing_controls,
    }
    configurations = defaultdict(dict)
    for a in attempts:
        if a["status"] == "valid":
            tag = a["teacher"]["sha256"] + "/" + str(a["budget"])
            # Choose the replication without inspecting its physical trajectory or outcome.
            rank = fingerprint([SEED, a["batch"], a["path"]])
            reps = configurations[tag]
            if a["instance"] not in reps or rank < reps[a["instance"]][0]:
                reps[a["instance"]] = (rank,a)
    release["per_teacher_and_dose_unique_episode"] = {tag:describe([a for _,a in cases.values()])
                                                       for tag,cases in configurations.items()}
    with tempfile.TemporaryDirectory(prefix="lite-admit-",dir=out.parent) as tmp:
        prepared=Path(tmp)/"release"
        prepared.mkdir()
        for s in ("train","dev"):
            write_rows(prepared/(s+".jsonl"),by_split[s])
        write_rows(prepared/"attempts.jsonl",attempts)
        release["files_sha256"]={name:digest(prepared/name) for name in ("train.jsonl","dev.jsonl","attempts.jsonl")}
        (prepared/"manifest.json").write_text(json.dumps(release,sort_keys=True,indent=2,allow_nan=False)+"\n")
        prepared.rename(out)
    print(json.dumps({k:release[k] for k in ("all_attempts","chosen_physical_episodes","admitted")},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--permit",required=True,type=Path)
    p.add_argument("--batches",nargs="+")
    p.add_argument("--additional-cohort",type=Path,action="append",default=[])
    p.add_argument("--paired-quality", action="store_true", help="Exclude confirmed harmful demonstrations and prioritize actual immediate native handoffs on verified normal states")
    p.add_argument("--max-per-task",type=int,default=8)
    a=p.parse_args()
    require_permit(a.permit,"fit")
    if a.max_per_task<1:
        p.error("--max-per-task must be positive")
    export(a.study.resolve(),a.out.resolve(),a.batches,a.max_per_task,a.additional_cohort,a.paired_quality)


if __name__=="__main__":
    main()
