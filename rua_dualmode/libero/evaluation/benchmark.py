"""Record additional provenance around the unchanged harness control and scoring loop."""
import hashlib
import json
import os
from pathlib import Path
import time

from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark


class RecordedLIBERO(LIBEROBenchmark):
    def reset(self, task):
        from rua_dualmode.libero.benchmark.libero_plus.config import require_legacy
        require_legacy()
        self._start_wall = time.monotonic()
        obs = super().reset(task)
        self._start_sim = float(self._env.sim.data.time)
        self._steps_executed = 0
        self._post_wait_hash = hashlib.sha256(self._env.get_sim_state().tobytes()).hexdigest()
        self._initial_success = bool(self._env.check_success())
        return obs

    def step(self, action):
        result = super().step(action)
        self._steps_executed += 1
        return result

    def get_step_result(self, step_result):
        metrics = super().get_step_result(step_result)
        goal = bool(self._env.check_success())
        success = bool(metrics['success'])
        row = dict(suite=self.suite, task=self._task['task_id'], init=self._task.get('episode_idx', 0),
                   initial_success=self._initial_success, initial_post_wait_sha256=self._post_wait_hash,
                   success=success, final_predicate=goal, steps=self._steps_executed,
                   control_hz=self._env.env.control_freq, simulated_action_s=float(self._env.sim.data.time)-self._start_sim,
                   wall_s=time.monotonic()-self._start_wall, settle_steps=self.num_steps_wait,
                   termination='task_predicate' if goal else 'step_limit')
        with (Path(os.environ['RUA_METRIC_DIR'])/f'episodes-{os.getpid()}.jsonl').open('a') as out:
            out.write(json.dumps(row)+'\n')
        if success != goal or self._initial_success:
            raise RuntimeError(f'Invalid goal predicate at {self.suite}/{row["task"]}/{row["init"]}')
        return {'success':success}
