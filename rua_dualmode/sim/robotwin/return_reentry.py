"""Registered, budgeted physical correction followed by same-state ACT continuations."""
from rua_dualmode.paths import CHECKPOINT_DIR, POLICY_PYTHON as _POLICY_PYTHON, RUA_ROOT, RUN_DIR
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
import traceback

import cv2
import h5py
import numpy as np

from rua_dualmode.sim.robotwin.collect import CFG, CAMERAS, task_config, diagnostic
from rua_dualmode.sim.robotwin.evaluate import save_trajectory, write_json
from rua_dualmode.sim.robotwin.snapshot_probe import capture, restore, physical_vector as basic_physical_vector

ROOT = RUA_ROOT
POLICY_PYTHON = _POLICY_PYTHON


def physical_vector(env):
    # Include per-link poses: equal articulation qpos alone can hide different
    # floating-point forward-kinematics caches and hence different rendered RGB.
    pieces = [basic_physical_vector(env)]
    for articulation in env.scene.get_all_articulations():
        for link in articulation.get_links():
            pose = link.get_pose()
            pieces.extend([pose.p, pose.q])
            if hasattr(link, "linear_velocity"):
                pieces.extend([link.linear_velocity, link.angular_velocity])
    return np.concatenate([np.asarray(x).ravel() for x in pieces]).astype(np.float64)


def camera_rgb(observation):
    return {c: cv2.resize(observation["observation"][c]["rgb"], (224, 224), interpolation=cv2.INTER_AREA) for c in CAMERAS}


def hashes(images):
    return {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in images.items()}


def terminal(env):
    obs = env.get_obs()
    return {"rgb": camera_rgb(obs), "actual_full_qpos": np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()],
            "diagnostic": diagnostic(env), "physical_vector": physical_vector(env)}


def create_env(case, replay_prefix=False):
    os.chdir(CFG["robotwin_root"])
    sys.path.insert(0, CFG["robotwin_root"])
    import sapien
    def create_scene(engine, config=None):
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene = create_scene
    cls = getattr(importlib.import_module("envs." + case["task"]), case["task"])
    env = cls()
    setup = task_config(case["task"], case["setting"])
    setup["eval_mode"] = True
    random.seed(0)
    # Recreate the source's two scene initializations, then restore all exported
    # physics/controller/RNG state. Source expert eligibility is already witnessed.
    env.setup_demo(now_ep_num=0, seed=case["seed"], is_test=True, **setup)
    info = None
    if replay_prefix:
        info = env.play_once()
        assert env.plan_success and env.check_success(), "Recorded source seed failed expert reconstruction"
    env.close_env()
    env.setup_demo(now_ep_num=0, seed=case["seed"], is_test=True, **setup)
    if replay_prefix:
        sys.path.insert(0, str(Path(CFG["robotwin_root"]) / "description/utils"))
        from generate_episode_instructions import generate_episode_descriptions
        descriptions = generate_episode_descriptions(case["task"], [info["info"]], 2)
        env.set_instruction(str(np.random.choice(descriptions[0]["unseen"])))
    return env


def reconstruct_prefix(env, case):
    witness = json.loads((ROOT / case["witness"]).read_text())
    source = Path(witness["source"])
    episode = json.loads(source.read_text())
    assert env.get_instruction() == episode["instruction"]
    maxima = {"robot_qpos": 0.0, "robot_targets": 0.0, "mug_pose": 0.0, "rgb_max_abs": 0}
    with h5py.File(source.parent / "rollout.h5") as f:
        for i in range(case["source_step"]+1):
            obs = env.get_obs()
            expected = json.loads(f["offline_diagnostic_json"][i])
            errors = {
                "robot_qpos": float(np.abs(np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()] - f["actual_full_qpos"][i]).max()),
                "robot_targets": float(np.abs(np.asarray(obs["joint_action"]["vector"]) - f["robot_targets"][i]).max()),
                "mug_pose": float(np.abs(np.r_[env.mug.get_pose().p, env.mug.get_pose().q] - expected["mug_pose"]).max())}
            for key, value in errors.items():
                maxima[key] = max(maxima[key], value)
            if i in (0, case["source_step"]):
                maxima["rgb_max_abs"] = max(maxima["rgb_max_abs"], max(int(np.abs(camera_rgb(obs)[c].astype(np.int16)-f["rgb/"+c][i].astype(np.int16)).max()) for c in CAMERAS))
            assert max(maxima.values()) <= 1e-6, (i, maxima)
            if i % 50 == 0 or i == case["source_step"]:
                print("PREFIX_REPLAY", i, json.dumps(maxima), flush=True)
            if i < case["source_step"]:
                env.take_action(f["executed_action"][i])
    with (ROOT / case["failure_snapshot"]).open("rb") as f:
        source_snapshot = pickle.load(f)
    maxima["packed_physics_equal"] = env.scene.physx_system.pack() == source_snapshot["physics"]
    assert maxima["packed_physics_equal"], "Exported physical state differs after source replay"
    return {"mode": "real_action_prefix_replay", "native_controls": case["source_step"], **maxima}


def cross_restore(env, case):
    witness = json.loads((ROOT / case["witness"]).read_text())
    assert witness["valid_success"] and witness["replay_observable_match"]
    original_episode = json.loads(Path(witness["source"]).read_text())
    with (ROOT / case["failure_snapshot"]).open("rb") as f:
        state = pickle.load(f)  # This run's own trusted snapshot.
    restore(env, state)
    env.set_instruction(original_episode["instruction"])
    obs = env.get_obs()
    with h5py.File((ROOT / case["witness"]).parent / "trajectory.h5") as f:
        expected = json.loads(f["offline_diagnostic_json"][0])
        errors = {
            "robot_qpos": float(np.abs(np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()] - f["actual_full_qpos"][0]).max()),
            "robot_targets": float(np.abs(np.asarray(obs["joint_action"]["vector"]) - f["robot_targets"][0]).max()),
            "mug_pose": float(np.abs(np.r_[env.mug.get_pose().p, env.mug.get_pose().q] - expected["mug_pose"]).max()),
            "rgb_max_abs": max(int(np.abs(camera_rgb(obs)[c].astype(np.int16) - f["rgb/" + c][0].astype(np.int16)).max()) for c in CAMERAS),
        }
    errors["packed_physics_equal"] = env.scene.physx_system.pack() == state["physics"]
    assert max(errors[k] for k in ("robot_qpos", "robot_targets", "mug_pose")) <= 1e-6 and errors["rgb_max_abs"] == 0 and errors["packed_physics_equal"], errors
    assert env.take_action_cnt == case["source_step"] and not env.eval_success
    return errors


def correct_with_native_actions(env, case, output):
    from envs._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
    cfg = case["candidate_correction"]
    assert cfg["arm"] == "right" and cfg["gripper"] == "preserve_closed"
    # Public robot kinematics plus a fixed relative correction. No object pose,
    # hidden task phase or task success truth is used to choose a waypoint.
    target = np.asarray(env.robot.get_right_ee_pose(), dtype=float)
    target[2] += cfg["dz_m"]
    orientation_key = cfg["orientation"].removeprefix("official_")
    target[3:] = GRASP_DIRECTION_DIC[orientation_key]
    started = time.perf_counter()
    plan = env.robot.right_plan_path(target)
    planning_seconds = time.perf_counter() - started
    assert plan["status"] == "Success", "Correction planning failed"
    positions = np.asarray(plan["position"])
    assert positions.ndim == 2 and positions.shape[1] == 6 and np.isfinite(positions).all()
    indices = list(range(case["correction_stride"], len(positions), case["correction_stride"]))
    if not indices or indices[-1] != len(positions)-1:
        indices.append(len(positions)-1)
    assert len(indices) <= case["max_correction_controls"]
    assert env.take_action_cnt + len(indices) < env.step_lim
    base = np.asarray(env.robot.get_left_arm_jointState() + env.robot.get_right_arm_jointState())
    actions = []
    control_start = env.take_action_cnt
    started = time.perf_counter()
    for i in indices:
        action = base.copy()
        action[7:13] = positions[i]
        env.get_obs()
        env.take_action(action)
        actions.append(action)
        assert not env.eval_success, "Correction already solved task; not an ACT re-entry state"
    control_seconds = time.perf_counter() - started
    np.save(output / "correction_actions_robotwin_order.npy", np.asarray(actions))
    assert env.take_action_cnt - control_start == len(actions)
    return {"planning_seconds": planning_seconds, "control_wall_seconds": control_seconds,
            "native_controls": len(actions), "dense_planner_waypoints": len(positions),
            "start_counter": control_start, "end_counter": env.take_action_cnt,
            "remaining_action_budget": env.step_lim - env.take_action_cnt,
            "uses_hidden_object_state": False}


class Policy:
    def __init__(self, checkpoint, proof, log_path):
        self.log = log_path.open("w")
        command=[POLICY_PYTHON,"-u","-m","retry.policy_worker","--checkpoint",str(checkpoint)]
        if proof is None:
            original=CHECKPOINT_DIR / "Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt"
            assert Path(checkpoint).resolve()!=original.resolve(),"Original continuations always require an admitted case"
        else:command += ["--purpose","reentry","--case-manifest",str(proof)]
        self.process = subprocess.Popen(command,stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        self.audit = pickle.load(self.process.stdout)
        assert self.audit["ready"]

    def predict(self, images, language):
        pickle.dump({"image": [images[c] for c in CAMERAS], "lang": language}, self.process.stdin)
        self.process.stdin.flush()
        return pickle.load(self.process.stdout)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)
        self.log.close()


def rollout(env, policy, name, output, return_state, initial_vector, initial_rgb, checkpoint, seed=100000):
    if return_state is not None:
        restore(env, return_state)
    assert np.max(np.abs(physical_vector(env)-initial_vector)) <= 1e-6
    obs = env.get_obs()
    assert hashes(camera_rgb(obs)) == initial_rgb
    assert not env.check_success() and not env.eval_success
    start_counter = env.take_action_cnt
    rows, chunks = [], []
    cursor = 50  # A new handoff always begins at chunk index zero, regardless of global counter.
    inference_seconds = control_seconds = observation_seconds = rpc_seconds = 0.0
    started = time.perf_counter()
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        tick = time.perf_counter()
        obs = env.get_obs()
        images = camera_rgb(obs)
        observation_seconds += time.perf_counter()-tick
        if cursor == 50:
            tick = time.perf_counter()
            chunk = policy.predict(images, env.get_instruction())
            rpc_seconds += time.perf_counter()-tick
            inference_seconds += chunk["inference_seconds"]
            chunks.append(chunk)
            cursor = 0
        action = chunk["actions"][cursor][CFG["action_to_robotwin"]]
        cursor += 1
        rows.append({"rgb": images, "robot_targets": obs["joint_action"]["vector"],
                     "actual_full_qpos": np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()],
                     "executed_action": action, "chunk_index": len(chunks)-1,
                     "wall_seconds": time.perf_counter()-started, "diagnostic": diagnostic(env),
                     "physical_vector": physical_vector(env)})
        tick = time.perf_counter()
        env.take_action(action)
        control_seconds += time.perf_counter()-tick
    elapsed = time.perf_counter()-started
    last = terminal(env)
    result = {"method": name, "checkpoint": str(checkpoint), "task": env.task_name, "seed": seed,
              "scope": "conditional_reentry", "success": bool(env.eval_success), "official_final_success": bool(env.check_success()),
              "pid": os.getpid(), "policy_pid": policy.process.pid, "gpu": os.getenv("RETRY_PHYSICAL_GPUS"),
              "initial_counter": start_counter, "final_counter": env.take_action_cnt, "official_action_cap": env.step_lim,
              "continuation_actions": env.take_action_cnt-start_counter, "available_actions": env.step_lim-start_counter,
              "policy_calls": len(chunks), "episode_wall_seconds": elapsed, "inference_seconds": inference_seconds,
              "control_seconds": control_seconds, "observation_seconds": observation_seconds, "policy_roundtrip_seconds": rpc_seconds,
              "initial_rgb_sha256": initial_rgb, "native_baseline_evaluation": False}
    output.mkdir()
    save_trajectory(output, rows, chunks, result, last)
    with h5py.File(output / "rollout.h5", "a") as f:
        f.create_dataset("physical_vector", data=np.stack([r["physical_vector"] for r in rows]))
        f.create_dataset("terminal_physical_vector", data=last["physical_vector"])
    write_json(output / "result.json", result)
    return result, rows, last


def replay_gate(env, state, rows, last, maximum):
    restore(env, state)
    comparisons = []
    for i, row in enumerate(rows[:maximum]):
        obs = env.get_obs()
        state_error = float(np.abs(physical_vector(env)-row["physical_vector"]).max())
        rgb_error = max(int(np.abs(camera_rgb(obs)[c].astype(np.int16)-row["rgb"][c].astype(np.int16)).max()) for c in CAMERAS)
        comparisons.append({"step": i, "physical_max_abs": state_error, "rgb_max_abs": rgb_error})
        env.take_action(row["executed_action"])
    next_reference = rows[len(comparisons)] if len(comparisons) < len(rows) else last
    obs = env.get_obs()
    comparisons.append({"step": len(comparisons), "physical_max_abs": float(np.abs(physical_vector(env)-next_reference["physical_vector"]).max()),
                        "rgb_max_abs": max(int(np.abs(camera_rgb(obs)[c].astype(np.int16)-next_reference["rgb"][c].astype(np.int16)).max()) for c in CAMERAS)})
    return {"comparisons": comparisons, "pass": all(r["physical_max_abs"] <= 1e-6 and r["rgb_max_abs"] == 0 for r in comparisons)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--case", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--restore-mode", choices=["snapshot", "replay_prefix"], default="snapshot")
    args = p.parse_args()
    case_path = Path(args.case).resolve()
    case = json.loads(case_path.read_text())
    assert case["candidate_correction"]["orientation"] in ("official_front", "front")
    assert 0 < case["candidate_correction"]["dz_m"] <= 0.05
    assert case["execution_horizon"] == 50
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = time.time()
    summary = {"case": str(case_path), "case_sha256": hashlib.sha256(case_path.read_bytes()).hexdigest(),
               "case_id": case["case_id"], "scope": "conditional_reentry", "pid": os.getpid(),
               "gpu": os.getenv("RETRY_PHYSICAL_GPUS"), "status": "running", "methods": [], "causal_gate_pass": False}
    summary["restore_mode"] = args.restore_mode
    policies = []
    try:
        assert case["task"] == "hanging_mug", "This registered return-state pilot is task specific"
        env = create_env(case, replay_prefix=args.restore_mode == "replay_prefix")
        if args.restore_mode == "replay_prefix":
            summary["source_reconstruction"] = reconstruct_prefix(env, case)
        else:
            summary["source_reconstruction"] = cross_restore(env, case)
        print("SOURCE_RESTORED", json.dumps(summary["source_reconstruction"]), flush=True)
        summary["correction"] = correct_with_native_actions(env, case, output)
        print("CORRECTION", json.dumps(summary["correction"]), flush=True)
        obs = env.get_obs()
        assert not env.check_success()
        raw_state = capture(env)
        raw_vector, raw_rgb = physical_vector(env), camera_rgb(obs)
        # Define the common ACT starting state AFTER an explicit restore. This
        # includes canonical FK/render caches in the reference and does not
        # substitute historical pixels. Expert eligibility is verified below
        # from this very state; every branch must still match it exactly.
        restore(env, raw_state)
        canonical_obs = env.get_obs()
        canonical_vector, canonical_rgb = physical_vector(env), camera_rgb(canonical_obs)
        canonicalization = {"packed_physics_equal": env.scene.physx_system.pack() == raw_state["physics"],
                            "full_vector_max_abs": float(np.abs(raw_vector-canonical_vector).max()),
                            "rgb_max_abs": max(int(np.abs(raw_rgb[c].astype(np.int16)-canonical_rgb[c].astype(np.int16)).max()) for c in CAMERAS)}
        assert canonicalization["packed_physics_equal"] and canonicalization["full_vector_max_abs"] <= 1e-6
        summary["return_state_canonicalization"] = canonicalization
        return_state = capture(env)
        initial_vector, initial_rgb = canonical_vector, hashes(canonical_rgb)
        summary["state_vector_schema"] = "articulation qpos/qvel/qf/drives and link poses/available velocities; free-body poses/velocities"
        with (output / "return_snapshot.pkl").open("wb") as f:
            pickle.dump(return_state, f, protocol=5)
        np.save(output / "return_physical_vector.npy", initial_vector)
        # Privileged offline witness only; not part of any model rollout/budget.
        env.move(env.place_actor(env.mug, arm_tag="right", target_pose=env.rack.get_functional_point(0),
                                functional_point_id=0, constrain="align", pre_dis=0.05, dis=-0.05, pre_dis_axis="fp"))
        env.move(env.move_by_displacement(arm_tag="right", z=0.1, move_axis="arm"))
        summary["valid_expert_witness"] = bool(env.plan_success and env.check_success())
        assert summary["valid_expert_witness"], "Counted correction endpoint lacks a successful expert witness"
        checkpoints = {"official_RoboTwin_140K": CHECKPOINT_DIR / "Qwen3-VL-OFT-RoboTwin2-All/checkpoints/steps_140000_pytorch_model.pt"}
        for name in case["continuation_models"]:
            if name != "official_RoboTwin_140K":
                checkpoints[name] = RUN_DIR / "models" / name / "checkpoints/steps_200_pytorch_model.pt"
        proof = {"scope": "conditional_reentry", "case_id": case["case_id"], "case_sha256": summary["case_sha256"],
                 "valid_expert_witness": True, "return_state_success": False,
                 "remaining_action_budget": summary["correction"]["remaining_action_budget"],
                 "execution_horizon": case["execution_horizon"], "allowed_checkpoints": [str(p.resolve()) for p in checkpoints.values()]}
        proof_path = output / "admission.json"
        write_json(proof_path, proof)
        write_json(output / "summary.json", summary)
        for name in case["continuation_models"]:
            checkpoint = checkpoints[name].resolve()
            policy = Policy(checkpoint, proof_path, output / (name + "_policy.log"))
            policies.append(policy)
            result, rows, last = rollout(env, policy, name, output / name, return_state, initial_vector, initial_rgb, checkpoint)
            policy.close()
            gate = replay_gate(env, return_state, rows, last, case["replay_gate_controls"])
            result["replay_gate"] = gate
            summary["methods"].append(result)
            write_json(output / "summary.json", summary)
            print("METHOD_RESULT", json.dumps({k: v for k, v in result.items() if k not in ("replay_gate", "initial_rgb_sha256")}), flush=True)
            assert gate["pass"], "Snapshot replay gate failed; no causal comparison permitted"
        summary.update(status="completed", causal_gate_pass=True)
    except Exception as exc:
        summary.update(status="failed", error=repr(exc), traceback=traceback.format_exc())
        print(summary["traceback"], flush=True)
    finally:
        for policy in policies:
            policy.close()
        summary["elapsed_seconds"] = time.time()-started
        write_json(output / "summary.json", summary)
        print("REENTRY_COMPLETE", json.dumps({k: v for k, v in summary.items() if k not in ("methods", "traceback")}), flush=True)


if __name__ == "__main__":
    main()
