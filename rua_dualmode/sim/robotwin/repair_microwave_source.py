"""Bounded offline teacher: return through robot controls, then replan door motion.

Uses oracle door progress only for offline demonstration generation/witnesses.
It is never invoked by a deployed policy or the public failure monitor.
"""
from rua_dualmode.paths import RUA_ROOT
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import h5py
import numpy as np

from rua_dualmode.sim.robotwin.collect import Recorder
from rua_dualmode.sim.robotwin.event_reentry import construct


def return_then_open(env, target, after_return=None):
    target = np.asarray(target, dtype=float)
    assert target.shape == (14,) and np.isfinite(target).all()
    trace = []
    env.get_obs()
    env.take_action(target)  # Actual joint drives/physics, never set_qpos/set_pose.
    if after_return is not None:
        after_return()
    start = float(env.microwave.get_qpos()[0])
    trace.append({"primitive":"return_observed_robot_target", "door_qpos_offline":start, "control_counter":env.take_action_cnt})
    for i in range(50):
        if env.check_success(target=0.7):
            break
        env.move(env.grasp_actor(env.microwave, arm_tag="left", pre_grasp_dis=0.0,
                                 grasp_dis=0.0, contact_point_id=4))
        current = float(env.microwave.get_qpos()[0])
        trace.append({"primitive":"fresh_incremental_open", "iteration":i, "door_qpos_offline":current, "plan_success":bool(env.plan_success)})
        if not env.plan_success or current-start <= .001:
            break
        start = current
    return trace


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    case_path=Path(a.case).resolve();case=json.loads(case_path.read_text())
    root=RUA_ROOT
    source_path=(root/case["source_result"]).resolve()
    source=json.loads(source_path.read_text())
    assert case["task"]=="open_microwave" and not source["valid_success"] and source.get("reentry_history")
    output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=False)
    started=time.time();rec=None
    result={"task":case["task"],"setting":case["setting"],"seed":case["seed"],"kind":"D1","phase_index":source["phase_index"],
            "split":"validation","not_for_training":True,"origin":"repaired_existing_validation_state",
            "generator_version":"public_robot_target_return_then_fresh_door_expert_v1",
            "generator_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source":str(source_path),"reentry_history_reference":str(source_path.parent/"reentry_history"),
            "perturbation":source["perturbation"],"perturbation_applied":True,
            "pid":os.getpid(),"gpu":os.getenv("RETRY_PHYSICAL_GPUS"),"started_unix":started,
            "valid_success":False,"official_success":False,"plan_success":False,
            "teacher_scope":"offline privileged continuation, not a deployed geometry/Agent evaluation",
            "oft_raw_chunk":None,"oft_raw_chunk_reason":"offline expert generation"}
    try:
        with h5py.File(source_path.parent/"trajectory.h5") as f:
            phases=f["phase"].asstr()[:]
            i=int(np.flatnonzero(phases=="perturbation")[0])
            target=f["robot_targets"][i].tolist()
        env,checks=construct(case,offline_failed_source=True)
        result.update(source_reconstruction=checks,teacher_return_target=target)
        rec=Recorder(env,output);rec.segment=2;rec.phase="bridge_return_then_open";rec.label=True
        env._take_picture=rec.capture
        rec.capture()
        original_step=env.scene.step
        audit={"physics_ticks":0,"maximum_penetration_m":0.0}
        result["continuous_physics_audit"]=audit
        def checked_step():
            original_step();audit["physics_ticks"]+=1
            for contact in env.scene.get_contacts():
                if any("link" in b.entity.name for b in contact.bodies):
                    for point in contact.points:
                        audit["maximum_penetration_m"]=max(audit["maximum_penetration_m"],-float(point.separation))
            if audit["maximum_penetration_m"]>.005:raise RuntimeError("bridge penetration exceeded 5mm")
        env.scene.step=checked_step
        result["teacher_trace"]=return_then_open(env,target)
        rec.capture()
        result.update(plan_success=bool(env.plan_success),official_success=bool(env.check_success()))
        result["valid_success"]=result["plan_success"] and result["official_success"]
        if not result["valid_success"]:result["failure_reason"]="returned_robot_targets_then_opening_did_not_complete"
    except Exception as exc:
        result.update(failure_reason=repr(exc),traceback=traceback.format_exc())
        print(result["traceback"],flush=True)
    finally:
        result.update(frames=len(rec.rows) if rec else 0,elapsed_seconds=time.time()-started)
        if rec:rec.save(result)
        (output/"result.json").write_text(json.dumps(result,indent=2)+"\n")
        print("REPAIRED_SOURCE",json.dumps({k:v for k,v in result.items() if k not in ("perturbation","traceback","teacher_trace")}),flush=True)


if __name__=="__main__":main()
