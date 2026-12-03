"""Real SAPIEN replay-equivalence gate; no model or baseline success evaluation."""
import argparse
from copy import deepcopy
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import time

import numpy as np
import torch

from rua_dualmode.sim.robotwin.collect import CFG, CAMERAS, task_config


def physical_vector(env):
    import sapien
    values = []
    for art in env.scene.get_all_articulations():
        values.extend([art.get_qpos(), art.get_qvel(), art.get_qf()])
        for j in art.get_active_joints():
            values.extend([j.get_drive_target(), j.get_drive_velocity_target()])
    for actor in env.scene.get_all_actors():
        pose = actor.get_pose()
        values.extend([pose.p, pose.q])
        for component in actor.get_components():
            if isinstance(component, sapien.physx.PhysxRigidDynamicComponent):
                values.extend([component.linear_velocity, component.angular_velocity])
    return np.concatenate([np.asarray(v).ravel() for v in values]).astype(np.float64)


def capture(env):
    drives, forces = [], []
    for art in env.scene.get_all_articulations():
        forces.append(art.get_qf().copy())
        drives.append([(j.get_drive_target().copy(), j.get_drive_velocity_target().copy()) for j in art.get_active_joints()])
    return {"physics": env.scene.physx_system.pack(), "drives": drives, "forces": forces,
            "env": {k: deepcopy(getattr(env, k)) for k in ("take_action_cnt", "eval_success", "plan_success", "now_obs", "fix_gripper")},
            "robot": {k: deepcopy(getattr(env.robot, k)) for k in ("left_gripper_val", "right_gripper_val")},
            "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}


def restore(env, state):
    env.scene.physx_system.unpack(state["physics"])
    for art, drives, forces in zip(env.scene.get_all_articulations(), state["drives"], state["forces"]):
        art.set_qf(forces)
        for joint, (target, velocity) in zip(art.get_active_joints(), drives):
            assert len(target) == 1
            joint.set_drive_target(float(target[0]))
            joint.set_drive_velocity_target(float(velocity[0]))
    for key, value in state["env"].items():
        setattr(env, key, deepcopy(value))
    for key, value in state["robot"].items():
        setattr(env.robot, key, deepcopy(value))
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])


class PhaseReached(Exception):
    pass


def probe(task, phase, seed, output):
    os.chdir(CFG["robotwin_root"])
    sys.path.insert(0, CFG["robotwin_root"])
    import sapien
    def create_scene(engine, config=None):
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene = create_scene
    cls = getattr(importlib.import_module(f"envs.{task}"), task)
    env = cls()
    setup = task_config(task, "demo_clean")
    setup["eval_mode"] = True
    random.seed(seed)
    started = time.time()
    env.setup_demo(now_ep_num=0, seed=seed, **setup)
    moves = 0
    original_move = env.move
    def move(*a, **kw):
        nonlocal moves
        answer = original_move(*a, **kw)
        moves += 1
        if moves == phase:
            raise PhaseReached()
        return answer
    env.move = move
    if phase:
        try:
            env.play_once()
        except PhaseReached:
            pass
        assert moves == phase and env.plan_success
    env.move = original_move
    obs = env.get_obs()
    state = capture(env)
    initial = physical_vector(env)
    base = np.asarray(obs["joint_action"]["vector"], dtype=np.float64)
    actions = np.stack([base.copy() for _ in range(4)])
    actions[1, 1] += 0.005
    actions[2, 1] -= 0.005
    traces, restored_errors = [], []
    for branch in range(3):
        restore(env, state)
        restored_errors.append(float(np.abs(physical_vector(env) - initial).max()))
        snapshots = []
        for action in actions:
            env.take_action(action)
            observed = env.get_obs()
            snapshots.append((physical_vector(env), [observed["observation"][c]["rgb"].copy() for c in CAMERAS]))
        traces.append(snapshots)
    differences = []
    for branch in (1, 2):
        for step in range(len(actions)):
            p0, images0 = traces[0][step]
            p1, images1 = traces[branch][step]
            differences.append({"branch": branch, "action_index": step,
                "physical_max_abs": float(np.abs(p0 - p1).max()),
                "rgb_max_abs": max(int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max()) for a, b in zip(images0, images1)),
                "rgb_mean_abs": float(np.mean([np.abs(a.astype(np.float64) - b.astype(np.float64)).mean() for a, b in zip(images0, images1)]))})
    result = {"task": task, "phase_after_move": phase, "seed": seed, "pid": os.getpid(),
              "gpu": os.getenv("RETRY_PHYSICAL_GPUS"), "elapsed_seconds": time.time() - started,
              "snapshot_bytes": len(state["physics"]), "snapshot_sha256": hashlib.sha256(state["physics"]).hexdigest(),
              "restored_state_errors": restored_errors, "differences": differences,
              "physical_tolerance": 1e-6, "rgb_tolerance": 0,
              "same_state_causal_gate_pass": max(restored_errors) <= 1e-6 and all(d["physical_max_abs"] <= 1e-6 and d["rgb_max_abs"] == 0 for d in differences),
              "scope": "same-process prefix-state snapshot calibration only; not ACT re-entry success or cross-process restore"}
    output.mkdir(parents=True, exist_ok=False)
    with (output / "snapshot.pkl").open("wb") as f:
        pickle.dump(state, f, protocol=5)
    np.save(output / "replay_actions_robotwin_order.npy", actions)
    (output / "result.json").write_text(json.dumps(result, indent=2))
    print("SNAPSHOT_RESULT", json.dumps(result), flush=True)
    env.close_env(clear_cache=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=CFG["tasks"], required=True)
    p.add_argument("--phase", type=int, required=True)
    p.add_argument("--seed", type=int, default=2000)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    probe(a.task, a.phase, a.seed, Path(a.output).resolve())


if __name__ == "__main__":
    main()
