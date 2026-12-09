"""RoboTwin 2.0 (SAPIEN, bimanual ALOHA-AgileX) adapter for the Fermata dual-mode benchmarks.

Requires a RoboTwin 2.0 checkout at ``$ROBOTWIN_ROOT`` and its simulator environment.
State forking uses deterministic replay (reset seed + replay of every executed joint
target), which is bit-exact in RoboTwin's CPU PhysX backend.
"""

from __future__ import annotations

import importlib
import os
import random
import sys
from typing import Any

import numpy as np

from benchmarks.common.adapter import PublicObservation, SimEnvAdapter

DEFAULT_TASKS = ("hanging_mug", "open_microwave", "place_object_basket", "stack_bowls_three", "blocks_ranking_rgb")


class RoboTwinAdapter(SimEnvAdapter):
    arms = ("left", "right")
    embodiment_id = "aloha_robotwin"
    chunk_steps = 50

    def __init__(self, tasks: list[str] | None = None, setting: str = "demo_randomized",
                 num_init_states: int = 100, seed_offset: int = 100000, step_limit: int | None = None,
                 harness_version: str = "lite") -> None:
        from fermata.sim.robotwin.collect import CFG

        self.cfg = CFG
        self.setting = setting
        self._tasks = list(tasks or DEFAULT_TASKS)
        self._n = num_init_states
        self.seed_offset = seed_offset
        self.step_limit_override = step_limit
        self.harness_version = harness_version
        self.env = None
        self.task = None
        self.history: list[np.ndarray] = []
        self.key: tuple[str, int, int] | None = None
        self.init_qpos: np.ndarray | None = None
        os.chdir(CFG["robotwin_root"])
        if CFG["robotwin_root"] not in sys.path:
            sys.path.insert(0, CFG["robotwin_root"])

    # ---------------- episode control ----------------
    def task_names(self) -> list[str]:
        return list(self._tasks)

    def num_init_states(self, task: str) -> int:
        return self._n

    def max_steps(self, task: str) -> int:
        return int(self.step_limit_override or (self.env.step_lim if self.env is not None else 1000))

    def _make(self, task: str, seed: int) -> None:
        import torch
        from fermata.sim.robotwin.collect import task_config

        if self.env is not None:
            try:
                self.env.close_env()
            except Exception:
                pass
        cls = getattr(importlib.import_module(f"envs.{task}"), task)
        self.env = cls()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        setup = task_config(task, self.setting)
        setup.update(eval_mode=True)
        self.env.setup_demo(now_ep_num=seed, seed=seed, **setup)
        if self.step_limit_override:
            self.env.step_lim = int(self.step_limit_override)
        self.task = task

    def reset(self, task: str, init_state: int, seed: int = 0) -> PublicObservation:
        sim_seed = self.seed_offset + init_state + seed
        self._make(task, sim_seed)
        self.key = (task, init_state, seed)
        self.history = []
        self.instruction = self._instruction(task, sim_seed)
        obs = self.public_observation()
        self.init_qpos = np.asarray(obs.qpos, dtype=float).copy()
        return obs

    def _instruction(self, task: str, seed: int) -> str:
        try:
            from description.utils.generate_episode_instructions import generate_episode_descriptions

            info = self.env.info if hasattr(self.env, "info") else {}
            return generate_episode_descriptions(task, [info], 1)[0]["seen"][0]
        except Exception:
            return task.replace("_", " ")

    def public_observation(self, substeps: list | None = None) -> PublicObservation:
        from fermata.harness.executor import public_observe_core

        snap = public_observe_core(self.env)
        r = snap["robot"]
        ee = {a: np.asarray(r[f"{a}_ee_xyz_mm"], dtype=float) / 1000.0 for a in self.arms}
        grip = {a: float(r[f"{a}_gripper_aperture"]) for a in self.arms}
        extra = {"harness_snapshot": snap, "projection": snap["projection"]}
        if substeps:
            extra["substeps"] = substeps
        return PublicObservation(images=snap["images"], instruction=self.instruction,
                                 qpos=np.asarray(r["qpos_14"], dtype=np.float32), ee_xyz_m=ee, gripper=grip,
                                 step=int(self.env.take_action_cnt), extra=extra)

    def _substep(self) -> tuple:
        from fermata.sim.robotwin.public_observation import robot_measurements

        m = robot_measurements(self.env.robot)
        ee = {a: np.asarray(self.env.get_arm_pose(a), dtype=float)[:3] for a in self.arms}
        return m["actual_joint_vector"], ee, {a: float(g) for a, g in zip(self.arms, m["actual_gripper_normalized"])}

    def step_action_chunk(self, chunk: np.ndarray) -> PublicObservation:
        order = self.cfg["action_to_robotwin"]
        subs = []
        for action in np.asarray(chunk, dtype=float):
            if self.env.eval_success or self.env.take_action_cnt >= self.env.step_lim:
                break
            target = action[order]
            self.env.take_action(target)
            self.history.append(target.copy())
            subs.append(self._substep())
        return self.public_observation(subs)

    def success(self) -> bool:
        return bool(self.env.eval_success or self.env.check_success())

    # ---------------- state forking ----------------
    def snapshot(self) -> Any:
        return {"key": self.key, "history": [h.copy() for h in self.history]}

    def restore(self, state: Any) -> PublicObservation:
        task, init_state, seed = state["key"]
        self.reset(task, init_state, seed)
        for target in state["history"]:
            self.env.take_action(target)
        self.history = [h.copy() for h in state["history"]]
        return self.public_observation()

    # ---------------- agent mode ----------------
    def _executor(self, budget: int):
        from fermata.sim.robotwin.native_executor import NativeExecutor

        remaining = max(0, int(self.env.step_lim - self.env.take_action_cnt))
        # NativeExecutor.actions records every joint target; we append them to the replay log afterwards.
        return NativeExecutor(self.env, maximum_controls=min(budget, remaining))

    def execute_agent_decision(self, decision: dict[str, Any], budget_steps: int) -> dict[str, Any]:
        from fermata.harness.guards import LoopGuardStateCore
        from fermata.sim.robotwin.native_executor import TaskCompleted

        if "calls" not in decision:
            if self.harness_version == "full":
                from fermata.harness.robotwin.protocol import parse_and_validate_decision as parse
            elif self.harness_version == "lite":
                from fermata.harness.lite.protocol import parse_and_validate_decision_lite as parse
            else:
                from fermata.harness.protocol import parse_and_validate_decision_core as parse
            decision = parse(decision.get("raw", ""), allow_return_act=True)
        native = self._executor(budget_steps)
        guard = LoopGuardStateCore()
        if self.harness_version == "full":
            from fermata.harness.robotwin.executor import GenericToolExecutor

            tool = GenericToolExecutor(self.env, native, guard, init_qpos=self.init_qpos)
        else:
            if self.harness_version == "lite":
                from fermata.harness.lite.executor import GenericToolExecutorLite as Tool
            else:
                from fermata.harness.executor import GenericToolExecutorCore as Tool
            tool = Tool(self.env, native, guard, None, init_qpos=self.init_qpos)
        before = int(self.env.take_action_cnt)
        out: dict[str, Any] = {"return_act": False}
        try:
            result = tool.execute_round(decision["calls"], self.public_observation().extra["harness_snapshot"], 0)
            out["receipts"] = result[0]
            out["return_act"] = result[2] is not None
            out["return_act_spec"] = result[2]
        except TaskCompleted:
            out["completed"] = True
        # replay log: every native control target executed by the harness
        self.history.extend(np.asarray(a, dtype=float).copy() for a in native.actions)
        out["controls"] = int(self.env.take_action_cnt) - before
        return out

    def canonical_reset(self, mode: str = "table_repaired") -> dict[str, Any]:
        from fermata.harness.handoff import canonical_handoff_reset
        from fermata.sim.robotwin.native_executor import TaskCompleted

        native = self._executor(10 ** 6)
        try:
            details = canonical_handoff_reset(self.env, native, mode, init_qpos=self.init_qpos)
        except TaskCompleted:
            details = {"mode": mode, "completed_during_reset": True}
        self.history.extend(np.asarray(a, dtype=float).copy() for a in native.actions)
        return details

    def close(self) -> None:
        if self.env is not None:
            try:
                self.env.close_env()
            except Exception:
                pass
