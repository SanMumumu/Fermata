"""One official reset, one live world shared by both execution paths."""

from __future__ import annotations

import random
import os
import time
from types import SimpleNamespace

import numpy as np

from rua_dualmode.libero.state_forking.native import World, put_numeric
from .config import MATRIX, configure_sim, require_permit
from .observation_adapter import Observation


def reset_instance(env, suite, spec):
    task = suite.get_task(spec.task_index)
    if (task.name, task.language, task.problem_folder, task.bddl_file) != (
        spec.name,
        spec.registry_instruction,
        spec.suite,
        spec.name + ".bddl",
    ):
        raise ValueError("Live task differs from the statically resolved registry")
    if spec.trials != 1 or spec.init_index != 0:
        raise ValueError("Plus uses initial_states[0] once")
    states = suite.get_task_init_states(spec.task_index)
    env.seed(spec.seed)
    initial = env.reset()
    raw = env.set_init_state(states[spec.init_index])
    audit = {
        "reset_joints": np.asarray(initial["robot0_joint_pos"]).tolist(),
        "after_set_init_joints": np.asarray(raw["robot0_joint_pos"]).tolist(),
        "robot_variant": spec.robot_initial_state,
    }
    for _ in range(MATRIX["warmup"]):
        raw, _, _, _ = env.step([0.0] * 6 + [-1.0])
    audit["after_settling_joints"] = np.asarray(raw["robot0_joint_pos"]).tolist()
    return raw, audit


class PlusWorld(World):
    @classmethod
    def open(cls, spec, checkout, directory, permit, *, scope="evaluate"):
        require_permit(permit, scope)
        if scope not in {"evaluate", "fork"}:
            raise PermissionError("Invalid simulation scope")
        configure_sim(checkout, directory)
        from libero.libero import benchmark
        from libero.libero.envs import OffScreenRenderEnv
        import torch

        if spec.subtype == "glass_blur" and os.environ.get("PLUS_EXACT_GLASS") == "1":
            from libero.libero.envs import env_wrapper
            from .glass_noise import install
            install(env_wrapper)
        suite = benchmark.get_benchmark_dict()[spec.suite](task_order_index=0)
        random.seed(spec.seed)
        np.random.seed(spec.seed)
        torch.random.default_generator.manual_seed(spec.seed)
        # The virtual BDDL name tells Plus to configure the actual camera, noise and Panda variant.
        env = OffScreenRenderEnv(
            bddl_file_name=str(checkout / "libero/libero" / spec.bddl_request),
            controller="OSC_POSE",
            control_freq=20,
            camera_heights=256,
            camera_widths=256,
            camera_names=["agentview", "robot0_eye_in_hand"],
            camera_depths=True,
        )
        try:
            raw, audit = reset_instance(env, suite, spec)
            if env.language_instruction != spec.instruction:
                raise ValueError("Live BDDL instruction mismatch")
            w = cls.__new__(cls)
            w.spec = spec
            model = env.robots[0].robot_model
            audit["robot_model"] = type(model).__name__
            audit["model_init_qpos"] = np.asarray(model.init_qpos).tolist()
            if spec.robot_initial_state and not audit["robot_model"].endswith(
                f"Panda{spec.robot_initial_state}"
            ):
                raise ValueError("Plus constructed a different robot variant")
            audit["restored_matches_class_qpos"] = bool(
                np.allclose(audit["after_set_init_joints"], audit["model_init_qpos"], atol=1e-6)
            )
            if spec.category == "Camera":
                for key, value in spec.camera.items():
                    if not np.isclose(float(getattr(env.env, key)), value):
                        raise ValueError(f"Live camera parameter differs: {key}")
            w.reset_audit = audit
            w.on_tick = None
            w.deadline = float("inf")
            w.tick_limit = spec.max_ticks
            World.__init__(
                w,
                SimpleNamespace(_env=env),
                dict(
                    name=spec.registry_instruction,
                    suite=spec.suite,
                    task_id=spec.task_index,
                    episode_idx=spec.init_index,
                ),
                raw,
                spec.seed,
            )
            audit["goal_after_settling"] = bool(env.check_success())
            # The reference counts done on scored env.step calls after settling.
            # All physical calls, including those inside a long Python cell, cross the same tick boundary.
            w._env_step = env.step
            env.step = w._record_step
            return w
        except BaseException:
            env.close()
            raise

    def observation(self):
        return Observation.from_raw(self.obs, self.spec.registry_instruction)

    def public(self):
        return self.observation().public()

    def _record_step(self, action):
        if self.done or len(self.history) >= self.tick_limit or time.monotonic() >= self.deadline:
            raise RuntimeError("Control boundary reached")
        values = np.asarray(action)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ValueError("Invalid controller input")
        before_step = time.monotonic()
        raw, reward, done, info = self._env_step(action)
        self.last_control_interval = {"start_mono_s": before_step, "end_mono_s": time.monotonic()}
        self.obs, self.done, self.reward = raw, bool(done), float(reward)
        self.history.append(values.copy())
        if len(self.history) % 8 == 0 and not self.done:
            self.boundary_observations.append(self.public())
        if self.on_tick is not None:
            self.on_tick(self, values)
        return raw, reward, done, info

    def step(self, action):
        if np.asarray(action).shape != (7,) or action[-1] not in (-1, 1):
            raise ValueError("Expected a signed native OFT command")
        self._record_step(action)

    def host(self):
        arrays = super().host()
        env = self.bench._env
        for name in ("qpos", "qvel", "ctrl", "act"):
            put_numeric(arrays, "physics/" + name, getattr(env.sim.data, name))
        for name in (
            "cam_fovy",
            "light_pos",
            "light_dir",
            "light_diffuse",
            "light_specular",
            "light_ambient",
            "light_active",
            "mat_rgba",
            "geom_matid",
            "tex_rgb",
            "tex_data",
        ):
            put_numeric(arrays, "model/" + name, getattr(env.sim.model._model, name, None))
        return arrays

    def physics_key(self):
        from rua_dualmode.libero.state_forking.coupled_native import state_key

        return state_key(self.bench._env)

    def close(self):
        self.on_tick = None
        self.bench._env.step = self._env_step
        self.bench._env.close()
