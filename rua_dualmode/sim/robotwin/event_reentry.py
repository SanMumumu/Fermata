"""ACT re-entry at replay-verified expert-generated physical contact deviations."""
from rua_dualmode.paths import CHECKPOINT_DIR, RUN_DIR
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import h5py
import numpy as np

from rua_dualmode.sim.robotwin.collect import CFG, CAMERAS, task_config
from rua_dualmode.sim.robotwin.event_history import replay
from rua_dualmode.sim.robotwin.evaluate import write_json
from rua_dualmode.sim.robotwin.return_reentry import ROOT, Policy, camera_rgb, hashes, physical_vector, rollout


def construct(case, *, offline_failed_source=False):
    if case.get("reconstruction_method") in ("native_failure_and_program_events","registered_source_and_program_events"):
        assert not offline_failed_source
        if case.get("program_initial_case"):
            initial=json.loads(Path(case["program_initial_case"]).read_text())
            env,checks=construct(initial)
        else:
            from rua_dualmode.sim.robotwin.native_return_state import construct as native_construct
            initial={**case,"reconstruction_method":"native_failure_and_correction_history","correction_controls":0}
            env,checks=native_construct(initial)
        original_step=env.scene.step
        audit={"physics_ticks":0,"maximum_robot_task_penetration_m":0.0,
               "scope":"offline teacher-program admission only; never a policy input"}
        def audited_step():
            original_step();audit["physics_ticks"]+=1
            for contact in env.scene.get_contacts():
                if any("link" in b.entity.name for b in contact.bodies):
                    for point in contact.points:
                        audit["maximum_robot_task_penetration_m"]=max(audit["maximum_robot_task_penetration_m"],-float(point.separation))
        env.scene.step=audited_step
        try:checks["program_history_replay"]=replay(env,Path(case["program_history"]))
        finally:env.scene.step=original_step
        checks["program_physics_audit"]=audit
        assert not env.check_success() and not env.eval_success
        checks.update(return_counter=env.take_action_cnt,remaining_action_budget=env.step_lim-env.take_action_cnt)
        return env,checks
    if case.get("reconstruction_method")=="native_failure_and_correction_history":
        assert not offline_failed_source
        from rua_dualmode.sim.robotwin.native_return_state import construct as native_construct
        return native_construct(case)
    source = (ROOT / case["source_result"]).resolve()
    source_result = json.loads(source.read_text())
    if case.get("split")=="training_diagnostic":
        assert source_result["split"]=="train" and not source_result.get("not_for_training",False)
        assert hashlib.sha256(source.read_bytes()).hexdigest()==case["source_result_sha256"]
    else:assert source_result["split"] == "validation"
    assert source_result["valid_success"] or offline_failed_source, "Policy trials require a verified successful physical witness"
    os.chdir(CFG["robotwin_root"])
    sys.path.insert(0, CFG["robotwin_root"])
    import sapien
    def create_scene(engine, config=None):
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene = create_scene
    env = getattr(importlib.import_module("envs."+case["task"]), case["task"])()
    random.seed(case["seed"])
    env.setup_demo(now_ep_num=case["seed"], seed=case["seed"], **task_config(case["task"], case["setting"]))
    history = Path(source_result.get("reentry_history_reference", source.parent / "reentry_history"))
    checks = replay(env, history)
    env.set_instruction(case["instruction"])
    assert not env.check_success() and not env.eval_success
    checks["counter"] = env.take_action_cnt
    checks["remaining_action_budget"] = env.step_lim-env.take_action_cnt
    return env, checks


def prepare(case, case_path, output):
    env, checks = construct(case)
    images = camera_rgb(env.now_obs)
    np.savez_compressed(output / "return_reference.npz", physical_vector=physical_vector(env), **images)
    write_json(output / "construction_checks.json", checks)
    # The registered physical expert witness proves feasibility in a separate process
    # from all neural-policy trials, so it cannot contaminate their solver history.
    if case.get("expert_witness") == "recorded_targets_executed_native":
        source_path = (ROOT/case["source_result"]).resolve()
        source = json.loads(source_path.read_text())
        initial_counter = env.take_action_cnt
        original_step = env.scene.step
        audit = {"physics_ticks":0,"maximum_penetration_m":0.0}
        def checked_step():
            original_step();audit["physics_ticks"]+=1
            for contact in env.scene.get_contacts():
                if any("link" in b.entity.name for b in contact.bodies):
                    for point in contact.points:
                        audit["maximum_penetration_m"]=max(audit["maximum_penetration_m"],-float(point.separation))
            assert audit["maximum_penetration_m"]<=.005,"native witness penetration exceeded 5mm"
        env.scene.step = checked_step
        with h5py.File(source_path.parent/"trajectory.h5") as f:
            start = int(source["perturbation"]["frame_after"])
            assert f["supervision_mask"][start] and str(f["phase"].asstr()[start]).startswith("bridge_")
            # Fresh captures store same-frame drive targets; t+1 is the label.
            actions = f["robot_targets"][start+1:]
            assert actions.shape[1]==14 and np.isfinite(actions).all()
            assert len(actions)<=env.step_lim-env.take_action_cnt
            for action in actions:
                env.get_obs();env.take_action(action)
                if env.eval_success:break
        checks["native_witness"]={"controls":env.take_action_cnt-initial_counter,"recorded_targets":len(actions),**audit}
    elif case.get("expert_witness") == "return_then_incremental_door_open":
        from rua_dualmode.sim.robotwin.repair_microwave_source import return_then_open
        source = json.loads((ROOT / case["source_result"]).read_text())
        checks["teacher_trace"] = return_then_open(env, source["teacher_return_target"])
    elif case.get("expert_witness", "right_place_suffix") == "fresh_play_once":
        env.play_once()
    elif case["task"] == "hanging_mug":
        env.move(env.place_actor(env.mug, arm_tag="right", target_pose=env.rack.get_functional_point(0),
                                functional_point_id=0, constrain="align", pre_dis=0.05, dis=-0.05, pre_dis_axis="fp"))
        env.move(env.move_by_displacement(arm_tag="right", z=0.1, move_axis="arm"))
    else:
        raise ValueError("Register an expert witness appropriate for this task phase")
    valid = bool(env.plan_success and env.check_success())
    checks["valid_expert_witness"] = valid
    write_json(output / "construction_checks.json", checks)
    assert valid, "Reconstructed contact state failed the registered physical expert witness"
    checkpoints = {}
    for name in case["continuation_models"]:
        path = CHECKPOINT_DIR / "Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt" if name == "official_RoboTwin_140K" else RUN_DIR / "models" / name / "checkpoints/steps_200_pytorch_model.pt"
        checkpoints[name] = str(path.resolve())
    proof = {"scope": "conditional_reentry", "case_id": case["case_id"], "case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
             "valid_expert_witness": True, "return_state_success": False,
             "expert_witness": case.get("expert_witness", "right_place_suffix"),
             "remaining_action_budget": checks["remaining_action_budget"], "execution_horizon": 50,
             "allowed_checkpoints": list(checkpoints.values()), "checkpoints": checkpoints,
             "state_reconstruction": "complete recorded physical/control/render history from an official training setup; no physics unpack"}
    write_json(output / "admission.json", proof)
    return checks


def policy_trial(case, artifact, method, output):
    env, checks = construct(case)
    with np.load(artifact / "return_reference.npz") as expected:
        vector = physical_vector(env)
        images = camera_rgb(env.now_obs)
        assert np.abs(vector-expected["physical_vector"]).max() <= 1e-6
        assert all(np.array_equal(images[c],expected[c]) for c in CAMERAS)
    proof = json.loads((artifact / "admission.json").read_text())
    checkpoint = Path(proof["checkpoints"][method])
    policy = Policy(checkpoint, artifact / "admission.json", output / "policy.log")
    try:
        result, _, _ = rollout(env, policy, method, output / "trajectory", None, vector, hashes(images), checkpoint, seed=case["seed"])
        result.update(reconstruction=checks, causal_comparison_admissible=False,
                      split=case.get("split", "held_out_contact_state_on_training_layout"), source_result=case["source_result"])
        return result
    finally:
        policy.close()


def replay_gate(case, policy_output):
    env, checks = construct(case)
    env.get_obs()  # Same preflight observation as rollout().
    physical_max, rgb_max = 0.0, 0
    first_mismatch = None
    with h5py.File(policy_output / "trajectory/rollout.h5") as f:
        actions = f["executed_action"][:]
        for i, action in enumerate(actions):
            observed = env.get_obs()
            images = camera_rgb(observed)
            a = float(np.abs(physical_vector(env)-f["physical_vector"][i]).max())
            b = max(int(np.abs(images[c].astype(np.int16)-f["rgb/"+c][i].astype(np.int16)).max()) for c in CAMERAS)
            physical_max, rgb_max = max(physical_max,a), max(rgb_max,b)
            if first_mismatch is None and (a>1e-6 or b!=0):
                first_mismatch={"step":i,"physical_max_abs":a,"rgb_max_abs":b}
            env.take_action(action)
            if i%100==0:print("EVENT_FUTURE_GATE",i,physical_max,rgb_max,flush=True)
        last = env.get_obs()
        physical_max=max(physical_max,float(np.abs(physical_vector(env)-f["terminal_physical_vector"][:]).max()))
        rgb_max=max(rgb_max,max(int(np.abs(camera_rgb(last)[c].astype(np.int16)-f["terminal_rgb/"+c][:].astype(np.int16)).max()) for c in CAMERAS))
    expected=json.loads((policy_output/"trajectory/result.json").read_text())
    return {"reconstruction":checks,"controls_replayed":len(actions),"max_physical_error":physical_max,
            "max_rgb_error":rgb_max,"first_mismatch":first_mismatch,"model_inference_calls":0,
            "pass":physical_max<=1e-6 and rgb_max==0 and bool(env.eval_success)==expected["success"]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--case",required=True)
    p.add_argument("--mode",choices=["prepare","policy","replay_gate"],required=True)
    p.add_argument("--artifact")
    p.add_argument("--method")
    p.add_argument("--policy-output")
    p.add_argument("--output",required=True)
    a=p.parse_args()
    case_path=Path(a.case).resolve();case=json.loads(case_path.read_text())
    artifact=Path(a.artifact).resolve() if a.artifact else None
    policy_output=Path(a.policy_output).resolve() if a.policy_output else None
    output=Path(a.output).resolve();output.mkdir(parents=True,exist_ok=False)
    started=time.time()
    result={"mode":a.mode,"method":a.method,"case":str(case_path),"case_id":case["case_id"],"pid":os.getpid(),"gpu":os.getenv("RETRY_PHYSICAL_GPUS"),"status":"running"}
    write_json(output/"result.json",result)
    try:
        if a.mode=="prepare":r=prepare(case,case_path,output)
        elif a.mode=="policy":
            assert a.method in case["continuation_models"]
            r=policy_trial(case,artifact,a.method,output)
        else:r=replay_gate(case,policy_output)
        result.update(status="completed",result=r)
    except Exception as exc:
        result.update(status="failed",error=repr(exc),traceback=traceback.format_exc())
        print(result["traceback"],flush=True)
    finally:
        result["elapsed_seconds"]=time.time()-started
        write_json(output/"result.json",result)
        print("EVENT_REENTRY",json.dumps({k:v for k,v in result.items() if k!='traceback'}),flush=True)


if __name__=="__main__":main()
