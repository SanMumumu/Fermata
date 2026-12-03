"""Replayable physical control history for expert-generated recovery states."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import random
import time

import numpy as np
import torch

from rua_dualmode.sim.robotwin.return_reentry import camera_rgb, physical_vector


class EventHistory:
    def __init__(self, env):
        self.env = env
        self.events = []
        self.render_depth = 0
        self.original = {"arm": env.robot.set_arm_joints, "gripper": env.robot.set_gripper,
                         "step": env.scene.step, "render": env._update_render, "observe": env.get_obs}
        def arm(position, velocity, arm_tag):
            self.events.append(("arm", np.asarray(position).copy(), np.asarray(velocity).copy(), str(arm_tag)))
            return self.original["arm"](position, velocity, arm_tag)
        def gripper(value, arm_tag, gripper_eps=0.1):
            self.events.append(("gripper", float(value), str(arm_tag), float(gripper_eps)))
            return self.original["gripper"](value, arm_tag, gripper_eps)
        def step():
            self.events.append(("step",))
            return self.original["step"]()
        def render():
            if self.render_depth == 0:
                self.events.append(("render", np.random.get_state() if env.crazy_random_light else None))
            self.render_depth += 1
            try:
                return self.original["render"]()
            finally:
                self.render_depth -= 1
        def observe():
            self.events.append(("observe", np.random.get_state() if env.crazy_random_light else None))
            self.render_depth += 1
            try:
                return self.original["observe"]()
            finally:
                self.render_depth -= 1
        env.robot.set_arm_joints = arm
        env.robot.set_gripper = gripper
        env.scene.step = step
        env._update_render = render
        env.get_obs = observe

    def checkpoint(self, folder, metadata):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        assert self.events and self.events[-1][0] == "observe", "Capture a real observation before checkpointing"
        assert not self.env.check_success() and not self.env.eval_success, "Re-entry source must be nonterminal"
        state = {"metadata": metadata, "events": list(self.events),
                 "env_flags": {k: deepcopy(getattr(self.env, k)) for k in ("take_action_cnt", "eval_success", "plan_success", "step_lim", "fix_gripper")},
                 "numpy_rng": np.random.get_state(), "python_rng": random.getstate(),
                 "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
        with (folder / "events.pkl").open("wb") as f:
            pickle.dump(state, f, protocol=5)
        images = camera_rgb(self.env.now_obs)
        np.savez_compressed(folder / "reference.npz", physical_vector=physical_vector(self.env), **images)
        report = {"events": len(self.events), "physics_ticks": sum(e[0] == "step" for e in self.events),
                  "event_file_sha256": hashlib.sha256((folder / "events.pkl").read_bytes()).hexdigest(),
                  "physics_pack_sha256": hashlib.sha256(self.env.scene.physx_system.pack()).hexdigest(),
                  "construction": "native joint/gripper controls and real physics/render calls; no physical-state unpack",
                  "metadata": metadata}
        (folder / "checkpoint.json").write_text(json.dumps(report, indent=2))
        return report


def replay(env, checkpoint):
    checkpoint = Path(checkpoint)
    report = json.loads((checkpoint / "checkpoint.json").read_text())
    assert hashlib.sha256((checkpoint / "events.pkl").read_bytes()).hexdigest() == report["event_file_sha256"]
    with (checkpoint / "events.pkl").open("rb") as f:
        data = pickle.load(f)  # Generated locally by this study.
    started = time.time()
    for event in data["events"]:
        if event[0] == "arm":
            env.robot.set_arm_joints(event[1], event[2], event[3])
        elif event[0] == "gripper":
            env.robot.set_gripper(event[1], event[2], event[3])
        elif event[0] == "step":
            env.scene.step()
        elif event[0] in ("render", "observe"):
            if event[1] is not None:
                np.random.set_state(event[1])
            (env._update_render if event[0] == "render" else env.get_obs)()
        else:
            raise ValueError("Unknown recorded event")
    for key, value in data["env_flags"].items():
        setattr(env, key, deepcopy(value))
    np.random.set_state(data["numpy_rng"])
    random.setstate(data["python_rng"])
    torch.set_rng_state(data["torch_rng"])
    torch.cuda.set_rng_state_all(data["cuda_rng"])
    with np.load(checkpoint / "reference.npz") as expected:
        errors = {"physical_max_abs": float(np.abs(physical_vector(env)-expected["physical_vector"]).max()),
                  "rgb_max_abs": max(int(np.abs(camera_rgb(env.now_obs)[c].astype(np.int16)-expected[c].astype(np.int16)).max()) for c in camera_rgb(env.now_obs))}
    errors.update(events=len(data["events"]), elapsed_seconds=time.time()-started,
                  physics_pack_equal=hashlib.sha256(env.scene.physx_system.pack()).hexdigest() == report["physics_pack_sha256"])
    assert errors["physical_max_abs"] <= 1e-6 and errors["rgb_max_abs"] == 0 and errors["physics_pack_equal"], errors
    return errors
