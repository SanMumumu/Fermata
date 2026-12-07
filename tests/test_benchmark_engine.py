"""CPU-only smoke tests of the simulator-agnostic benchmark engine with a toy adapter."""

from __future__ import annotations

import copy
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np

from benchmarks.common import cli, closed_loop, counterfactual
from benchmarks.common.adapter import PublicObservation, SimEnvAdapter
from benchmarks.common.libero_mujoco import LiberoMujocoAdapter
from benchmarks.common.policy import KinematicFailureMonitor, LinearStateForkingRouter
from rua_unified.embodiment import load_embodiment_config


class ToyAdapter(SimEnvAdapter):
    """1-D point robot that stalls at x=0.5 under ACT; the Agent can push it to the goal x=1."""

    arms = ("arm",)

    def task_names(self):
        return ["toy"]

    def num_init_states(self, task):
        return 4

    def max_steps(self, task):
        return 200

    def reset(self, task, init_state, seed=0):
        self.x, self.t, self.g = 0.1 * init_state / 4, 0, 0.0
        return self.public_observation()

    def public_observation(self, substeps=None):
        extra = {"substeps": substeps} if substeps else {}
        q = np.array([self.x, 0, 0, 0, 0, 0, self.g], dtype=np.float32)
        return PublicObservation(images={"cam": np.zeros((4, 4, 3), np.uint8)}, instruction="reach",
                                 qpos=q, ee_xyz_m={"arm": np.array([self.x, 0, 0])}, gripper={"arm": self.g},
                                 step=self.t, extra=extra)

    def step_action_chunk(self, chunk):
        subs = []
        for a in chunk:
            self.x = min(0.5, self.x + float(a[0])) if self.x < 0.5 else self.x
            self.t += 1
            subs.append((np.array([self.x, 0, 0, 0, 0, 0, self.g]), {"arm": np.array([self.x, 0, 0])}, {"arm": self.g}))
        return self.public_observation(subs)

    def success(self):
        return self.x >= 1.0

    def snapshot(self):
        return copy.deepcopy((self.x, self.t, self.g))

    def restore(self, state):
        self.x, self.t, self.g = copy.deepcopy(state)
        return self.public_observation()

    def execute_agent_decision(self, decision, budget_steps):
        n = 0
        for call in decision.get("calls", []):
            if call["tool"] == "move":
                self.x += call["delta_mm"][0] / 1000.0
                n += 5
                self.t += 5
        return {"controls": n, "return_act": True}

    def canonical_reset(self, mode="table_repaired"):
        return {"mode": mode}

    def fixed_program(self, task):
        return {"calls": [{"tool": "move", "delta_mm": [100, 0, 0]}]}


class ToyPolicy:
    def act(self, obs):
        return np.full((8, 7), 0.02, dtype=np.float32)

    def agent(self, obs, signal):
        return {"calls": [{"tool": "move", "delta_mm": [600, 0, 0]}]}

    def close(self):
        pass


def test_parse_range():
    assert cli.parse_range("0:3,7") == [0, 1, 2, 7]


def test_counterfactual_five_branches():
    router = LinearStateForkingRouter({"w": [1.0], "b": 0.0, "threshold": -1.0})
    row = counterfactual.evaluate_case(
        ToyAdapter(), ToyPolicy(), "toy", 0, branches=counterfactual.BRANCHES, router=router, cut_step=None,
        seed=0, agent_budget=100, agent_rounds=2, reset_mode="table_repaired",
        monitor_kwargs={"earliest_step": 40})
    assert row["status"] == "forked", row
    b = row["branches"]
    assert set(b) == set(counterfactual.BRANCHES)
    assert not b["act_continue"]["success"] and not b["reset_act"]["success"]
    assert b["agent_act"]["success"] and b["router"]["success"]
    assert all(v["start_step"] == row["cut_step"] for v in b.values()), "branches must start from the same state"
    s = counterfactual.summarize([row])
    assert s["agent_act_success_rate"] == 1.0 and s["act_continue_success_rate"] == 0.0


def test_closed_loop_dual_vs_act_only():
    kw = dict(seed=0, router=None, max_switches=2, agent_budget=100, agent_rounds=2,
              reset_mode="table_repaired", monitor_kwargs={"earliest_step": 40})
    dual = closed_loop.run_episode(ToyAdapter(), ToyPolicy(), "toy", 1, mode="dual", **kw)
    base = closed_loop.run_episode(ToyAdapter(), ToyPolicy(), "toy", 1, mode="act_only", **kw)
    assert dual["success"] and dual["switches"] == 1
    assert not base["success"] and base["switches"] == 0


def test_benchmark_monitors_use_adapter_embodiment(monkeypatch):
    env = ToyAdapter()
    env.embodiment = load_embodiment_config("franka_libero")
    closed_monitor = Mock(wraps=KinematicFailureMonitor)
    cut_monitor = Mock(wraps=KinematicFailureMonitor)
    monkeypatch.setattr(closed_loop, "KinematicFailureMonitor", closed_monitor)
    monkeypatch.setattr(counterfactual, "KinematicFailureMonitor", cut_monitor)
    kwargs = dict(seed=0, router=None, agent_budget=100, agent_rounds=2,
                  reset_mode="table_repaired", monitor_kwargs={"earliest_step": 40})

    result = closed_loop.run_episode(env, ToyPolicy(), "toy", 0, mode="dual", max_switches=2, **kwargs)
    assert result["switches"] == 1
    assert closed_monitor.call_count == 2
    assert all(call.kwargs["embodiment"] is env.embodiment for call in closed_monitor.call_args_list)

    counterfactual.evaluate_case(env, ToyPolicy(), "toy", 0, branches=("act_continue",), cut_step=40, **kwargs)
    assert cut_monitor.call_args.kwargs["embodiment"] is env.embodiment


def test_libero_adapter_creates_env_from_configured_package(monkeypatch, tmp_path):
    package = ModuleType("custom_libero")
    package.get_libero_path = Mock(return_value=tmp_path)
    benchmark = ModuleType("custom_libero.benchmark")
    task = SimpleNamespace(problem_folder="suite", bddl_file="task.bddl", language="reach")
    suite = SimpleNamespace(n_tasks=1, get_task=Mock(return_value=task))
    benchmark.get_benchmark_dict = Mock(return_value={"suite": lambda: suite})
    envs = ModuleType("custom_libero.envs")
    envs.OffScreenRenderEnv = Mock()
    for module in (package, benchmark, envs):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(LiberoMujocoAdapter, "libero_module", package.__name__)

    adapter = LiberoMujocoAdapter(["suite"], resolution=64)
    env, instruction = adapter.make_env("suite", 0, seed=17)

    envs.OffScreenRenderEnv.assert_called_once_with(
        bddl_file_name=str(tmp_path / "suite" / "task.bddl"), camera_heights=64, camera_widths=64,
    )
    env.seed.assert_called_once_with(17)
    assert instruction == "reach"
