"""Real expert/perturbation continuations; never replay stale future labels."""
from rua_dualmode.paths import RUA_ROOT, resolve as _resolve_path
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from copy import deepcopy

import cv2
import h5py
import numpy as np
import yaml

ROOT = RUA_ROOT
CFG = json.loads((ROOT / "configs/study.json").read_text())
for _k in ("run_root", "robotwin_root", "starvla_root"):
    CFG[_k] = str(_resolve_path(CFG[_k]))
CAMERAS = CFG["camera_order"]
TO_MODEL = CFG["robotwin_to_action"]


class FinishedPhysicalBridge(Exception):
    """The registered controller completed its attempt; do not replay a stale suffix."""

# Boundaries are AFTER completed official move calls. Subsequent official
# actions are then freshly constructed from the perturbed physical state.
PHASES = {
    "hanging_mug": [(0, "pre_grasp", "left"), (2, "left_holding", "left"),
                    (4, "before_right_regrasp", "right"), (6, "hanging_alignment", "right")],
    "open_microwave": [(0, "handle_approach", "left"), (1, "handle_contact", "left"),
                       (3, "partial_open", "left"), (5, "opening_contact", "left")],
}


def task_config(task, setting):
    base = Path(CFG["robotwin_root"])
    args = yaml.safe_load((base / f"task_config/{setting}.yml").read_text())
    registry = yaml.safe_load((base / "task_config/_embodiment_config.yml").read_text())
    robot = registry[args["embodiment"][0]]["file_path"]
    emb = yaml.safe_load((base / robot / "config.yml").read_text())
    args.update(task_name=task, task_config=setting, left_robot_file=robot,
                right_robot_file=robot, left_embodiment_config=emb,
                right_embodiment_config=emb, dual_arm_embodied=True,
                embodiment_name=args["embodiment"][0], need_plan=True,
                save_data=False, render_freq=0, eval_mode=False,
                save_path=str(Path(CFG["run_root"]) / "data"))
    return args


def diagnostic(env):
    """Privileged offline measurements; kept outside model input fields."""
    out = {"left_ee": env.get_arm_pose("left"), "right_ee": env.get_arm_pose("right")}
    if env.task_name == "hanging_mug":
        out.update(mug_pose=np.r_[env.mug.get_pose().p, env.mug.get_pose().q].tolist(),
                   rack_pose=np.r_[env.rack.get_pose().p, env.rack.get_pose().q].tolist())
    else:
        out["door_qpos"] = env.microwave.get_qpos().tolist()
    contacts = []
    for c in env.scene.get_contacts():
        for point in c.points:
            contacts.append({"bodies": [b.entity.name for b in c.bodies],
                             "separation": float(point.separation),
                             "impulse": np.asarray(point.impulse).tolist()})
    out["contacts"] = contacts
    return out


class Recorder:
    def __init__(self, env, directory):
        self.env = env
        self.rows = []
        self.directory = directory
        self.phase = "expert_prefix"
        self.segment = 0
        self.label = True
        self.moves = 0
        self.start = time.monotonic()
        self.full_joint_names = (["left_entity/" + j.get_name() for j in env.robot.left_entity.get_active_joints()] +
                                 ["right_entity/" + j.get_name() for j in env.robot.right_entity.get_active_joints()])
        self.gripper_indices = [env.robot.left_active_joints.index(env.robot.left_gripper[0][0]),
                                len(env.robot.left_active_joints) + env.robot.right_active_joints.index(env.robot.right_gripper[0][0])]

    def capture(self, observation=None):
        obs = self.env.get_obs() if observation is None else observation
        q = np.asarray(obs["joint_action"]["vector"], dtype=np.float32)
        real = self.env.robot.get_left_arm_real_jointState() + self.env.robot.get_right_arm_real_jointState()
        self.rows.append({
            "rgb": [cv2.resize(obs["observation"][c]["rgb"], (224, 224), interpolation=cv2.INTER_AREA) for c in CAMERAS],
            "action": q[TO_MODEL], "robot_targets": q,
            "actual_arm_qpos": np.asarray(real, dtype=np.float32),
            "actual_full_qpos": np.r_[self.env.robot.left_entity.get_qpos(), self.env.robot.right_entity.get_qpos()],
            "phase": self.phase, "label": self.label, "segment": self.segment,
            "move": self.moves, "wall_seconds": time.monotonic() - self.start,
            "diagnostic": diagnostic(self.env),
        })

    def save(self, result):
        if not self.rows:
            return
        path = self.directory / "trajectory.h5"
        with h5py.File(path, "w") as f:
            f.attrs["metadata"] = json.dumps(result)
            f.attrs["full_qpos_joint_names"] = json.dumps(self.full_joint_names)
            f.attrs["actual_arm_qpos_gripper_note"] = "arm entries measured; entries 6/13 are commanded grippers; use actual_gripper_qpos for measurements"
            for key in ["action", "robot_targets", "actual_arm_qpos", "actual_full_qpos", "segment", "move", "wall_seconds"]:
                f.create_dataset(key, data=np.asarray([r[key] for r in self.rows]))
            f.create_dataset("actual_gripper_qpos", data=np.asarray([r["actual_full_qpos"][self.gripper_indices] for r in self.rows]))
            f.create_dataset("supervision_mask", data=np.asarray([r["label"] and result["valid_success"] for r in self.rows]))
            dt = h5py.string_dtype("utf-8")
            f.create_dataset("phase", data=[r["phase"] for r in self.rows], dtype=dt)
            f.create_dataset("offline_diagnostic_json", data=[json.dumps(r["diagnostic"]) for r in self.rows], dtype=dt)
            for i, camera in enumerate(CAMERAS):
                f.create_dataset(f"rgb/{camera}", data=np.stack([r["rgb"][i] for r in self.rows]),
                                 chunks=(1, 224, 224, 3), compression="lzf")
        writer = cv2.VideoWriter(str(self.directory / "head.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 250 / 15, (224, 224))
        for r in self.rows:
            writer.write(cv2.cvtColor(r["rgb"][0], cv2.COLOR_RGB2BGR))
        writer.release()


def run_episode(args):
    os.chdir(CFG["robotwin_root"])
    sys.path.insert(0, CFG["robotwin_root"])
    import sapien
    import torch
    # Scope device selection to this process; leave simulator source untouched.
    def create_scene(engine, config=None):
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    sapien.Engine.create_scene = create_scene
    cls = getattr(importlib.import_module(f"envs.{args.task}"), args.task)
    env = cls()
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.time()
    result = dict(task=args.task, setting=args.setting, seed=args.seed,
                  kind="D0" if args.phase < 0 else "D1", phase_index=args.phase,
                  split=getattr(args, "split", "train"),
                  pid=os.getpid(), gpu=os.environ.get("RETRY_PHYSICAL_GPUS"),
                  started_unix=started, valid_success=False, official_success=False,
                  plan_success=False, perturbation_applied=False,
                  oft_raw_chunk=None, oft_raw_chunk_reason="expert generation; no OFT inference",
                  source=args.source, controller="official play_once with replanning",
                  generator_version="physical_perturbation_v4_expert_prefilter",
                  generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(Path(sys.modules[cls.__module__].__file__).read_bytes()).hexdigest())
    micro_controller = getattr(args, "micro_bridge_controller", "regrasp")
    if args.task == "open_microwave" and args.phase >= 1 and micro_controller == "target_return":
        result.update(generator_version="physical_perturbation_v5_target_return",
                      controller="return observed robot target then freshly planned incremental door opening")
    rec = None
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        setup = task_config(args.task, args.setting)
        env.setup_demo(now_ep_num=args.seed, seed=args.seed, **setup)
        if args.phase < 0:
            # Follow official collection: reject failed expert seeds without
            # expensive RGB capture, then physically replay a successful expert
            # plan at the SAME reset seed. D1 never uses these cached paths.
            prefilter_start = time.time()
            try:
                env.play_once()
                source_ok = bool(env.plan_success and env.check_success())
            except Exception as e:
                source_ok = False
                result["expert_failure_traceback"] = traceback.format_exc()
                result["expert_prefilter_error"] = str(e)
            result["expert_prefilter_seconds"] = time.time() - prefilter_start
            result["expert_prefilter_success"] = source_ok
            if not source_ok:
                result["failure_reason"] = "official_expert_prefilter_rejected"
                return result
            setup.update(need_plan=False, left_joint_path=deepcopy(env.left_joint_path),
                         right_joint_path=deepcopy(env.right_joint_path))
            env.close_env()
            random.seed(args.seed)
            env.setup_demo(now_ep_num=args.seed, seed=args.seed, **setup)
            result["recorded_expert_replay"] = True
        result["renderer_device"] = str(env.scene.render_system.device)
        print("READY", json.dumps(result), flush=True)
        rec = Recorder(env, directory)
        env._take_picture = rec.capture
        history = None
        if getattr(args, "record_history", False) or (args.task == "open_microwave" and args.phase >= 1 and micro_controller == "target_return"):
            assert args.phase >= 0, "History checkpoints are defined at D1 perturbation boundaries"
            env.step_lim = {"hanging_mug": 900, "open_microwave": 1500}[args.task]
            original_step = env.scene.step
            audit = {"physics_ticks": 0, "maximum_penetration_m": 0.0}
            result["continuous_physics_audit"] = audit
            def checked_step():
                original_step()
                if rec.segment < 1:
                    return
                audit["physics_ticks"] += 1
                for contact in env.scene.get_contacts():
                    if any("link" in b.entity.name or "mug" in b.entity.name for b in contact.bodies):
                        for point in contact.points:
                            audit["maximum_penetration_m"] = max(audit["maximum_penetration_m"], -float(point.separation))
                if audit["maximum_penetration_m"] > 0.005:
                    raise RuntimeError("continuous construction/bridge penetration exceeded 5mm")
            env.scene.step = checked_step
            if getattr(args, "record_history", False):
                from rua_dualmode.sim.robotwin.event_history import EventHistory
                history = EventHistory(env)
        original_move = env.move
        target, name, arm = PHASES[args.task][args.phase] if args.phase >= 0 else (-1, "original", "left")
        rng = np.random.default_rng(args.seed * 100 + max(0, args.phase))
        magnitude = rng.uniform(0.015, 0.035)
        offset = rng.normal(size=3)
        offset[2] = abs(offset[2]) * 0.4
        offset = offset / np.linalg.norm(offset) * magnitude

        def perturb():
            before = diagnostic(env)
            before_robot_targets = np.asarray(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState(), dtype=float).tolist()
            rec.phase, rec.label = "perturbation", False
            rec.segment += 1
            rec.capture()

            # Real planned joint controls with physical contacts, no set_pose/qpos.
            original_move(env.move_by_displacement(arm_tag=arm, x=float(offset[0]), y=float(offset[1]), z=float(offset[2])))
            after = diagnostic(env)
            rec.segment += 1
            rec.phase, rec.label = "bridge_" + name, True
            result.update(perturbation_applied=True, perturbation={"phase": name, "arm": arm,
                          "requested_offset_m": offset.tolist(), "before": before, "after": after,
                          "frame_after": len(rec.rows)})
            if not env.plan_success:
                raise RuntimeError("perturbation_planner_failed")
            before_ee, after_ee = np.asarray(before[arm + "_ee"]), np.asarray(after[arm + "_ee"])
            result["perturbation"]["actual_displacement_m"] = float(np.linalg.norm(after_ee[:3] - before_ee[:3]))
            if result["perturbation"]["actual_displacement_m"] < 0.005:
                raise RuntimeError("ineffective_perturbation_under_5mm")
            # Reject significant penetrations involving moving robot/object.
            for c in after["contacts"]:
                if c["separation"] < -0.005 and any("link" in n or "mug" in n for n in c["bodies"]):
                    raise RuntimeError("invalid_penetration_over_5mm")
            rec.capture()

            if history:
                if args.task == "hanging_mug":
                    bp, ap = np.asarray(before["mug_pose"]), np.asarray(after["mug_pose"])
                    object_delta = float(np.linalg.norm(ap[:3]-bp[:3]))
                    rotation_delta = float(2*np.arccos(np.clip(abs(np.dot(ap[3:], bp[3:])), 0, 1)))
                    object_changed = object_delta > .002 or rotation_delta > .02
                    deviation = {"object_translation_m": object_delta, "object_rotation_rad": rotation_delta}
                else:
                    door_delta = float(np.abs(np.asarray(after["door_qpos"])-before["door_qpos"]).max())
                    object_changed = door_delta > .01
                    deviation = {"door_joint_delta_rad": door_delta}
                deviation["measured_category"] = "combined" if object_changed else "robot_pose"
                result["perturbation"].update(deviation)
                result["reentry_history"] = history.checkpoint(directory / "reentry_history", {
                    "task": args.task, "setting": args.setting, "seed": args.seed,
                    "split": result["split"], "phase": name, "phase_index": args.phase,
                    "source_result": str(directory / "result.json"), "initialization": "single_training_setup",
                    "state_counter": env.take_action_cnt, "not_for_training": result["split"] != "train",
                    **deviation})

            if args.task == "open_microwave" and target >= 1:
                if micro_controller == "target_return":
                    from rua_dualmode.sim.robotwin.repair_microwave_source import return_then_open
                    result["perturbation"]["bridge_primitives"] = ["return_observed_robot_target", "fresh_incremental_door_opening"]
                    result["teacher_return_target"] = before_robot_targets
                    result["teacher_trace"] = return_then_open(env, before_robot_targets, after_return=rec.capture)
                    raise FinishedPhysicalBridge()
                # V1 evidence: contact perturbation can leave the official
                # incremental opening grasp with no feasible target. Re-establish
                # contact physically before resuming its freshly computed loop.
                result["perturbation"]["bridge_primitives"] = ["open_left_gripper", "retreat_up_and_back", "regrasp_current_handle"]
                original_move(env.open_gripper(arm_tag=arm))
                original_move(env.move_by_displacement(arm_tag=arm, y=-0.03, z=0.025))
                original_move(env.grasp_actor(env.microwave, arm_tag=arm, pre_grasp_dis=0.08, contact_point_id=0))
                if not env.plan_success:
                    raise RuntimeError("bridge_regrasp_planner_failed")
                rec.capture()

        def move(*a, **kw):
            value = original_move(*a, **kw)
            rec.moves += 1
            if args.phase >= 0 and rec.moves == target and env.plan_success:
                perturb()
            return value

        env.move = move
        try:
            if target == 0:
                perturb()
            env.play_once()
        except FinishedPhysicalBridge:
            pass
        rec.capture()
        result.update(official_success=bool(env.check_success()), plan_success=bool(env.plan_success))
        result["valid_success"] = result["official_success"] and result["plan_success"] and (args.phase < 0 or result["perturbation_applied"])
        if not result["valid_success"]:
            result["failure_reason"] = "phase_not_reached" if args.phase >= 0 and not result["perturbation_applied"] else "official_expert_continuation_failed"
    except Exception as e:
        result.update(failure_reason=f"{type(e).__name__}: {e}", traceback=traceback.format_exc())
        print(result["traceback"], flush=True)
    finally:
        result.update(elapsed_seconds=time.time() - started, frames=len(rec.rows) if rec else 0,
                      completed_unix=time.time())
        if rec:
            rec.save(result)
        pending = directory / "result.json.tmp"
        pending.write_text(json.dumps(result, indent=2))
        pending.replace(directory / "result.json")
        print("RESULT", json.dumps({k: v for k, v in result.items() if k not in ("perturbation", "traceback")}), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=CFG["tasks"], required=True)
    p.add_argument("--setting", choices=["demo_clean", "demo_randomized"], default="demo_clean")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--phase", type=int, default=-1)
    p.add_argument("--source")
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["train", "validation"], default="train")
    p.add_argument("--record-history", action="store_true")
    p.add_argument("--micro-bridge-controller", choices=["regrasp", "target_return"], default="regrasp")
    args = p.parse_args()
    if not -1 <= args.phase <= 3:
        p.error("phase must be -1 or 0..3")
    run_episode(args)


if __name__ == "__main__":
    main()
