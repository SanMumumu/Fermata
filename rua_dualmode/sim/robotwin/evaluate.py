"""New-model development evaluation using official setup, scoring and action caps."""
from rua_dualmode.paths import POLICY_PYTHON as _POLICY_PYTHON, RUA_ROOT
import argparse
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
import hashlib

import cv2
import h5py
import numpy as np

from rua_dualmode.sim.robotwin.collect import CFG, CAMERAS, diagnostic, task_config

POLICY_PYTHON = _POLICY_PYTHON


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def save_trajectory(folder, rows, chunks, result, terminal):
    with h5py.File(folder / "rollout.h5", "w") as f:
        f.attrs["metadata"] = json.dumps(result)
        for key in ("executed_action", "actual_full_qpos", "robot_targets", "wall_seconds", "chunk_index"):
            f.create_dataset(key, data=np.asarray([r[key] for r in rows]))
        if "actual_joint_vector" in rows[0]:
            f.create_dataset("actual_joint_vector", data=np.asarray([r["actual_joint_vector"] for r in rows]))
            f.create_dataset("executed_chunk_cursor", data=np.asarray([r["executed_chunk_cursor"] for r in rows]))
            f.create_dataset("policy_prediction_this_control", data=np.asarray([r["policy_prediction_this_control"] for r in rows]))
            f.create_dataset("control_source", data=[r["control_source"] for r in rows], dtype=h5py.string_dtype())
            f.create_dataset("public_monitor_json", data=[json.dumps(r["monitor"]) for r in rows], dtype=h5py.string_dtype())
        for c in CAMERAS:
            f.create_dataset("rgb/" + c, data=np.stack([r["rgb"][c] for r in rows]),
                             chunks=(1, 224, 224, 3), compression="lzf")
        f.create_dataset("oft_raw_chunks", data=np.stack([r["actions"] for r in chunks]))
        f.create_dataset("oft_normalized_chunks", data=np.stack([r["normalized_actions"] for r in chunks]))
        f.create_dataset("offline_diagnostic_json", data=[json.dumps(r["diagnostic"]) for r in rows], dtype=h5py.string_dtype())
        for c in CAMERAS:
            f.create_dataset("terminal_rgb/" + c, data=terminal["rgb"][c])
        f.create_dataset("terminal_actual_full_qpos", data=terminal["actual_full_qpos"])
        f.attrs["terminal_offline_diagnostic_json"] = json.dumps(terminal["diagnostic"])
    video = cv2.VideoWriter(str(folder / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (224, 224))
    for r in rows:
        video.write(cv2.cvtColor(r["rgb"]["head_camera"], cv2.COLOR_RGB2BGR))
    video.write(cv2.cvtColor(terminal["rgb"]["head_camera"], cv2.COLOR_RGB2BGR))
    video.release()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=CFG["tasks"], required=True)
    p.add_argument("--setting", choices=["demo_clean", "demo_randomized"], required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument("--candidate-start", type=int, default=100000)
    p.add_argument("--max-candidates", type=int, default=50)
    p.add_argument("--horizon", type=int, choices=[10, 25, 50], default=50)
    p.add_argument("--cohort", help="Completed common expert-valid cohort; skips per-model seed reselection")
    p.add_argument("--cohort-offset", type=int, default=0, help="Continue an untested suffix of a frozen cohort")
    p.add_argument("--monitor-config")
    p.add_argument("--execution-mode", choices=["fixed", "shadow", "adaptive", "early_replan", "hold"], default="fixed")
    p.add_argument("--hold-controls", type=int, default=5)
    p.add_argument("--purpose", choices=["development", "formal", "training_failure_collection"], default="development")
    p.add_argument("--formal-registry")
    args = p.parse_args()
    assert 1 <= args.hold_controls <= 25
    monitor_config = None
    if args.execution_mode != "fixed":
        assert args.monitor_config and args.horizon == 50, "Public interventions are compared against the H50 action policy"
        monitor_path = Path(args.monitor_config).resolve()
        monitor_config = json.loads(monitor_path.read_text())
        args.monitor_config = str(monitor_path)
    cohort = None
    cohort_path = Path(args.cohort).resolve() if args.cohort else None
    if cohort_path:
        cohort = json.loads(cohort_path.read_text())
        assert args.cohort_offset >= 0
        assert cohort["status"] == "completed" and len(cohort["cases"]) >= args.cohort_offset + args.episodes
        assert cohort["task"] == args.task and cohort["setting"] == args.setting
        args.candidate_start = cohort["candidate_start"]
    checkpoint = Path(args.checkpoint).resolve()
    training = json.loads((checkpoint.parent.parent / "manifest.json").read_text())
    assert training["status"] == "completed" and training["head_weight_delta_l2"] > 0
    output = Path(args.output).resolve()
    if args.purpose == "training_failure_collection":
        assert cohort and cohort.get("scope") == "training_failure_collection"
        assert 50000 <= args.candidate_start < 100000
        output.relative_to(Path(CFG["run_root"])/"training_rollouts")
    elif args.purpose == "formal":
        assert cohort and cohort.get("scope")=="formal" and cohort["target_episodes"]==100
        assert args.candidate_start==CFG["formal_candidate_seed_start"]==200000 and args.formal_registry
        registry_path=Path(args.formal_registry).resolve();registry=json.loads(registry_path.read_text())
        assert registry["status"]=="frozen_before_formal_policy_evaluation"
        project=RUA_ROOT
        for relative,expected_hash in registry["native_runtime_sha256"].items():
            assert hashlib.sha256((project/relative).read_bytes()).hexdigest()==expected_hash,"Formal ACT runtime changed: "+relative
        registered_cohorts=[c for c in registry["cohorts"] if Path(c["path"]).resolve()==cohort_path]
        assert len(registered_cohorts)==1 and hashlib.sha256(cohort_path.read_bytes()).hexdigest()==registered_cohorts[0]["sha256"]
        registered=[m for m in registry["models"].values() if Path(m["checkpoint"]).resolve()==checkpoint]
        assert len(registered)==1
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==registered[0]["checkpoint_sha256"]
        assert hashlib.sha256((checkpoint.parent.parent/"dataset_statistics.json").read_bytes()).hexdigest()==registered[0]["normalization_sha256"]
        assert hashlib.sha256((checkpoint.parent.parent/"config.yaml").read_bytes()).hexdigest()==registered[0]["model_config_sha256"]
        assert args.execution_mode==registered[0]["execution_mode"] and args.horizon==registered[0]["execution_horizon"]
    else:
        assert args.candidate_start >= 100000
        assert cohort is None or cohort.get("scope", "development") == "development"
    output.mkdir(parents=True, exist_ok=False)
    overall = time.time()
    result = {**vars(args), "pid": os.getpid(), "gpu": os.getenv("RETRY_PHYSICAL_GPUS"),
              "started_unix": overall, "status": "running", "accepted": [], "rejected": [],
              "baseline_comparison": "historical aggregate only", "same_state_causal_claim": False}
    if args.purpose == "training_failure_collection":
        result.update(baseline_comparison="not a benchmark estimate; unlabelled training-source trajectories",data_split="train")
    if args.purpose == "formal":
        result.update(formal_registry=str(registry_path),formal_registry_sha256=hashlib.sha256(registry_path.read_bytes()).hexdigest(),data_split="formal")
    if cohort:
        result.update(cohort=str(cohort_path), cohort_sha256=hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
                      expert_eligibility="shared frozen cohort", initialization_checks=[])
    write_json(output / "summary.json", result)
    policy_log = (output / "policy_worker.log").open("w")
    worker = subprocess.Popen([POLICY_PYTHON, "-u", "-m", "retry.policy_worker", "--checkpoint", str(checkpoint)],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=policy_log)
    try:
        ready = pickle.load(worker.stdout)
        assert ready["ready"]
        result.update(policy_pid=worker.pid, model_audit=ready["audit"])
        os.chdir(CFG["robotwin_root"])
        sys.path.insert(0, CFG["robotwin_root"])
        sys.path.insert(0, str(Path(CFG["robotwin_root"]) / "description/utils"))
        from generate_episode_instructions import generate_episode_descriptions
        import sapien
        def create_scene(engine, config=None):
            if config is not None:
                sapien.physx.set_scene_config(config)
            return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
        sapien.Engine.create_scene = create_scene
        cls = getattr(importlib.import_module(f"envs.{args.task}"), args.task)
        env = cls()
        conf = task_config(args.task, args.setting)
        conf.update(eval_mode=True, save_data=False)
        random.seed(cohort["policy_seed"] if cohort else args.candidate_start // 100000 - 1)
        case_map = {c["seed"]: c for c in cohort["cases"][args.cohort_offset:args.cohort_offset+args.episodes]} if cohort else {}
        candidate_seeds = list(case_map) if cohort else range(args.candidate_start, args.candidate_start + args.max_candidates)
        for seed in candidate_seeds:
            if len(result["accepted"]) >= args.episodes:
                break
            number = case_map[seed]["index"] if cohort else len(result["accepted"])
            print("CANDIDATE", seed, flush=True)
            if cohort:
                import torch
                from rua_dualmode.sim.robotwin.return_reentry import physical_vector
                case = case_map[seed]
                assert case["expert_success"]
                with Path(case["rng"]).open("rb") as f:
                    rng = pickle.load(f)
                random.setstate(rng["before_setup"]["python"])
                # Initialize planners, then reset exactly as the official
                # expert-check -> policy-reset flow. The frozen cohort already
                # supplies expert eligibility, so it is not reselected here.
                env.setup_demo(now_ep_num=number, seed=seed, is_test=True, **conf)
                env.close_env()
                env.setup_demo(now_ep_num=number, seed=seed, is_test=True, **conf)
                instruction = case["instruction"]
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                torch.cuda.set_rng_state_all(rng["cuda"])
            else:
                try:
                    env.setup_demo(now_ep_num=number, seed=seed, is_test=True, **conf)
                    episode_info = env.play_once()
                    expert_ok = bool(env.plan_success and env.check_success())
                    env.close_env()
                except Exception as e:
                    result["rejected"].append({"seed": seed, "reason": str(e), "traceback": traceback.format_exc()})
                    write_json(output / "summary.json", result)
                    continue
                if not expert_ok:
                    result["rejected"].append({"seed": seed, "reason": "official_expert_rejected"})
                    write_json(output / "summary.json", result)
                    continue
                env.setup_demo(now_ep_num=number, seed=seed, is_test=True, **conf)
                descriptions = generate_episode_descriptions(args.task, [episode_info["info"]], args.episodes)
                instruction = str(np.random.choice(descriptions[0]["unseen"]))
            env.set_instruction(instruction)
            folder = output / f"seed_{seed}"
            folder.mkdir()
            rows, chunks = [], []
            pred_s = control_s = observation_s = diagnostic_s = ipc_s = 0.0
            monitor_s, monitor_events, hold_controls, shortened_chunk_replans = 0.0, 0, 0, 0
            monitor = None
            if monitor_config:
                from rua_dualmode.monitor.failure_monitor import PublicFailureMonitor
                monitor = PublicFailureMonitor(args.task, monitor_config)
            from rua_dualmode.sim.robotwin.public_observation import robot_measurements
            cursor, chunk_horizon, hold_remaining = 0, args.horizon, 0
            hold_target = None
            initialization_check = None
            started = time.perf_counter()
            chunk = None
            while env.take_action_cnt < env.step_lim and not env.eval_success:
                tick = time.perf_counter()
                observation = env.get_obs()
                images = {c: cv2.resize(observation["observation"][c]["rgb"], (224, 224), interpolation=cv2.INTER_AREA) for c in CAMERAS}
                observation_s += time.perf_counter() - tick
                if cohort and env.take_action_cnt == 0:
                    with np.load(case["reference"]) as reference:
                        initialization_check = {"seed": seed,
                            "physical_max_abs": float(np.abs(physical_vector(env)-reference["physical_vector"]).max()),
                            "rgb_max_abs": max(int(np.abs(images[c].astype(np.int16)-reference[c].astype(np.int16)).max()) for c in CAMERAS)}
                    initial_vector = physical_vector(env)
                    np.save(folder / "initial_physical_vector.npy", initial_vector)
                    initialization_check["actual_physical_sha256"] = hashlib.sha256(initial_vector.tobytes()).hexdigest()
                    initialization_check["actual_rgb_sha256"] = {c: hashlib.sha256(images[c].tobytes()).hexdigest() for c in CAMERAS}
                    initialization_check["exact_initial_pairing_verified"] = initialization_check["physical_max_abs"] <= 1e-6 and initialization_check["rgb_max_abs"] == 0
                    result["initialization_checks"].append(initialization_check)
                    print("COHORT_INITIAL", json.dumps(initialization_check), flush=True)
                    # This remains an official seeded native rollout. Differences
                    # are reported, and exact pairing is not claimed when false.
                tick = time.perf_counter()
                public = robot_measurements(env.robot)
                signal = None
                if monitor:
                    signal = monitor.update(images=images, actual_joint_vector=public["actual_joint_vector"],
                                            commanded_joint_vector=public["commanded_joint_vector"], step=env.take_action_cnt)
                    monitor_events += int(signal["request_replan"])
                if monitor:
                    monitor_s += time.perf_counter()-tick
                else:
                    diagnostic_s += time.perf_counter()-tick
                if args.execution_mode == "adaptive":
                    chunk_horizon = min(chunk_horizon, signal["suggested_horizon"])
                    if signal["request_replan"] and cursor >= monitor_config["minimum_replan_spacing"]:
                        chunk_horizon = cursor
                elif args.execution_mode == "early_replan" and signal["request_replan"] and cursor >= monitor_config["minimum_replan_spacing"]:
                    chunk_horizon = cursor
                elif args.execution_mode == "hold" and signal["request_replan"] and hold_remaining == 0:
                    hold_remaining = args.hold_controls
                    hold_target = public["actual_joint_vector"].copy()
                    hold_target[[6, 13]] = public["commanded_joint_vector"][[6, 13]]
                prediction_this_control = False
                if hold_remaining:
                    action = hold_target.copy()
                    hold_remaining -= 1
                    hold_controls += 1
                    control_source = "hold_measured_arm_preserve_gripper_command"
                    executed_cursor = -1
                    chunk = None  # Fresh ACT observation after the counted hold.
                else:
                    if chunk is None or cursor >= chunk_horizon:
                        shortened_chunk_replans += int(chunk is not None and cursor < args.horizon)
                        prediction_this_control = True
                        tick = time.perf_counter()
                        pickle.dump({"image": [images[c] for c in CAMERAS], "lang": instruction}, worker.stdin)
                        worker.stdin.flush()
                        chunk = pickle.load(worker.stdout)
                        ipc_s += time.perf_counter() - tick
                        pred_s += chunk["inference_seconds"]
                        chunks.append(chunk)
                        cursor = 0
                        chunk_horizon = signal["suggested_horizon"] if args.execution_mode == "adaptive" else args.horizon
                    action = chunk["actions"][cursor][CFG["action_to_robotwin"]]
                    executed_cursor = cursor
                    cursor += 1
                    control_source = "act"
                tick = time.perf_counter()
                row = {"rgb": images, "robot_targets": observation["joint_action"]["vector"],
                       "actual_joint_vector": public["actual_joint_vector"], "control_source": control_source, "monitor": signal,
                       "executed_chunk_cursor": executed_cursor, "policy_prediction_this_control": prediction_this_control,
                       "actual_full_qpos": np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()],
                       "executed_action": action, "chunk_index": len(chunks) - 1,
                       "wall_seconds": time.perf_counter() - started, "diagnostic": diagnostic(env)}
                if args.purpose == "training_failure_collection":
                    row["physical_vector"] = physical_vector(env)
                diagnostic_s += time.perf_counter() - tick
                rows.append(row)
                tick = time.perf_counter()
                env.take_action(action)
                control_s += time.perf_counter() - tick
            wall = time.perf_counter() - started
            terminal_obs = env.get_obs()
            terminal = {"rgb": {c: cv2.resize(terminal_obs["observation"][c]["rgb"], (224, 224), interpolation=cv2.INTER_AREA) for c in CAMERAS},
                        "actual_full_qpos": np.r_[env.robot.left_entity.get_qpos(), env.robot.right_entity.get_qpos()],
                        "diagnostic": diagnostic(env)}
            if args.purpose == "training_failure_collection":
                terminal["physical_vector"] = physical_vector(env)
            ep = {"task": args.task, "setting": args.setting, "seed": seed, "instruction": instruction,
                  "success": bool(env.eval_success), "step_limit": env.step_lim, "control_steps": env.take_action_cnt,
                  "checkpoint": str(checkpoint), "pid": os.getpid(), "policy_pid": worker.pid,
                  "gpu": os.getenv("RETRY_PHYSICAL_GPUS"), "horizon": args.horizon, "policy_calls": len(chunks),
                  "episode_wall_seconds": wall, "inference_seconds": pred_s, "policy_roundtrip_seconds": ipc_s,
                  "control_seconds": control_s, "observation_seconds": observation_s,
                  "offline_diagnostic_seconds": diagnostic_s, "monitor_seconds": monitor_s, "agent_seconds": 0.0,
                  "execution_mode": args.execution_mode, "monitor_events": monitor_events, "hold_controls": hold_controls,
                  "hold_control_slots_per_event": args.hold_controls if args.execution_mode == "hold" else 0,
                  "shortened_chunk_replans": shortened_chunk_replans,
                  "monitor_config_sha256": hashlib.sha256(monitor_path.read_bytes()).hexdigest() if monitor_config else None,
                  "recording_io_outside_episode_clock": True, "continuation_eligibility": "offline review required",
                  "terminal_observation_saved_outside_episode_clock": True,
                  "failure_phase": None, "failure_phase_status": "unlabelled until offline diagnosis",
                  "final_official_success": bool(env.check_success())}
            ep.update(purpose=args.purpose, data_split="train" if args.purpose=="training_failure_collection" else args.purpose)
            if cohort:
                ep.update(cohort=str(cohort_path), cohort_initial_check=initialization_check)
            save_trajectory(folder, rows, chunks, ep, terminal)
            if args.purpose == "training_failure_collection":
                with h5py.File(folder/"rollout.h5", "a") as f:
                    f.create_dataset("physical_vector",data=np.stack([r["physical_vector"] for r in rows]),compression="lzf")
                    f.create_dataset("terminal_physical_vector",data=terminal["physical_vector"])
                    f.attrs["supervision_status"]="unlabelled; failed policy actions must not become successful BC labels"
            write_json(folder / "result.json", ep)
            result["accepted"].append(ep)
            write_json(output / "summary.json", result)
            print("EPISODE", json.dumps(ep), flush=True)
            env.close_env(clear_cache=True)
        result["status"] = "completed" if len(result["accepted"]) == args.episodes else "candidate_limit_reached"
        result["successes"] = sum(x["success"] for x in result["accepted"])
        result["denominator"] = len(result["accepted"])
        result["elapsed_seconds"] = time.time() - overall
        write_json(output / "summary.json", result)
    except Exception as e:
        result.update(status="failed", error=repr(e), traceback=traceback.format_exc())
        write_json(output / "summary.json", result)
        raise
    finally:
        if worker.poll() is None:
            worker.terminate()
            worker.wait(timeout=30)
        policy_log.close()


if __name__ == "__main__":
    main()
