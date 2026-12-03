"""Reconstruct a recorded native training rollout from its frozen cohort/history."""
import importlib
import json
import os
from pathlib import Path
import pickle
import random
import sys

import h5py
import numpy as np
import torch

from rua_dualmode.sim.robotwin.collect import CFG, CAMERAS, task_config
from rua_dualmode.sim.robotwin.public_observation import camera_projection
from rua_dualmode.sim.robotwin.return_reentry import camera_rgb, physical_vector


def reconstruct_training_prefix(source, stop, *, rgb_stride=1):
    return reconstruct_recorded_prefix(source, stop, scope="training_failure_collection", rgb_stride=rgb_stride)


def reconstruct_recorded_prefix(source, stop, *, scope, allow_successful_train_source=False, rgb_stride=1):
    source=Path(source).resolve();episode=json.loads(source.read_text())
    assert scope in ("training_failure_collection", "development") and episode.get("purpose")==scope
    assert episode["data_split"]==("train" if scope=="training_failure_collection" else "development")
    assert not episode["success"] or (scope=="training_failure_collection" and allow_successful_train_source)
    if scope=="training_failure_collection":
        assert 50000<=episode["seed"]<100000
    cohort=json.loads(Path(episode["cohort"]).read_text())
    assert cohort["scope"]==scope
    case=next(c for c in cohort["cases"] if c["seed"]==episode["seed"])
    os.chdir(CFG["robotwin_root"]);sys.path.insert(0,CFG["robotwin_root"])
    import sapien
    def create_scene(engine,config=None):
        if config is not None:sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(),sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene=create_scene
    env=getattr(importlib.import_module("envs."+episode["task"]),episode["task"])()
    conf=task_config(episode["task"],episode["setting"]);conf["eval_mode"]=True
    with Path(case["rng"]).open("rb") as f:rng=pickle.load(f)
    random.setstate(rng["before_setup"]["python"])
    env.setup_demo(now_ep_num=case["index"],seed=episode["seed"],is_test=True,**conf)
    env.close_env()
    env.setup_demo(now_ep_num=case["index"],seed=episode["seed"],is_test=True,**conf)
    env.set_instruction(case["instruction"])
    random.setstate(rng["python"]);np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"]);torch.cuda.set_rng_state_all(rng["cuda"])
    if rgb_stride < 1 or env.eval_video_path is not None:
        raise ValueError("Replay stride requires legal sampling and an offline scene without video side effects")
    maximum_physical,maximum_rgb,rgb_checks=0.0,0,0
    with h5py.File(source.parent/"rollout.h5") as f:
        assert 0<=stop<len(f["executed_action"])
        has_physical_vector="physical_vector" in f
        def measured_error(i):
            if has_physical_vector:
                return float(np.abs(physical_vector(env)-f["physical_vector"][i]).max())
            from rua_dualmode.sim.robotwin.collect import diagnostic
            actual=diagnostic(env); reference=json.loads(f["offline_diagnostic_json"][i])
            robot_qpos=np.r_[env.robot.left_entity.get_qpos(),env.robot.right_entity.get_qpos()]
            components=[float(np.abs(robot_qpos-f["actual_full_qpos"][i]).max())]
            components.extend(float(np.abs(np.subtract(actual[key],reference[key])).max())
                              for key in actual if key!="contacts")
            if i==0:
                components.append(float(np.abs(physical_vector(env)-np.load(source.parent/"initial_physical_vector.npy")).max()))
            return max(components)
        for i in range(stop+1):
            if i==stop or i % rgb_stride==0:
                observation=env.get_obs()
                rgb=camera_rgb(observation)
                if i==0:
                    initial_head_projection=camera_projection(observation["observation"]["head_camera"],rgb["head_camera"])
                b=max(int(np.abs(rgb[c].astype(np.int16)-f["rgb/"+c][i].astype(np.int16)).max()) for c in CAMERAS)
                rgb_checks+=1
            else:
                env._update_render()
                b=0
            a=measured_error(i)
            maximum_physical=max(maximum_physical,a);maximum_rgb=max(maximum_rgb,b)
            assert a<=1e-6 and b==0,(i,a,b)
            if i<stop:env.take_action(f["executed_action"][i])
            if i%100==0:print("TRAINING_PREFIX",i,maximum_physical,maximum_rgb,flush=True)
    assert not env.eval_success and not env.check_success()
    return env,episode,{"prefix_controls":stop,"physical_max_abs":maximum_physical,"rgb_max_abs":maximum_rgb,
        "physics_unpack_calls":0,"counter":env.take_action_cnt,"remaining_action_budget":env.step_lim-env.take_action_cnt,
        "full_physical_trace_comparison":has_physical_vector,"prefix_rgb_stride":rgb_stride,
        "prefix_rgb_checks":rgb_checks,"fork_rgb_matched":True,
        "public_initial_head_projection":initial_head_projection.tolist()}
