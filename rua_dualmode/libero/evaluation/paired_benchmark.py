"""Run the native StarVLA control/eval loop from the original CaPtain post-calibration state."""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from captain_harness.server import env_server
from robosuite import macros
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
from vla_eval.benchmarks.libero.utils import preprocess_libero_image
from rua_dualmode.libero.evaluation.benchmark import RecordedLIBERO
from rua_dualmode.libero.evaluation.captain_server import record_start

ROOT=RUA_ROOT
OFFICIAL=CAPTAIN_ROOT / 'harness'


class PairedLIBERO(RecordedLIBERO):
    def get_tasks(self):
        tasks=super().get_tasks()
        selected=os.environ.get('PAIR_TASK_ID')
        return tasks if selected is None else [task for task in tasks if task['task_id']==int(selected)]

    def reset(self,task):
        from rua_dualmode.libero.benchmark.libero_plus.config import require_legacy
        require_legacy()
        self.cleanup()
        self._start_wall=time.monotonic()
        if 'PAIR_INIT_INDEX' in os.environ:task['episode_idx']=int(os.environ['PAIR_INIT_INDEX'])
        suite=task['suite'];task_id=task['task_id'];idx=task['episode_idx']
        out=Path(os.environ['RUA_METRIC_DIR'])/f'initial-{suite}-{task_id}-{idx}'
        out.mkdir()
        args=env_server.build_parser().parse_args([
            '--suite',suite,'--task_id'.replace('_', '-'),str(task_id),'--seed',str(self.env_seed),'--init-state-index',str(idx),
            '--libero-checkout',os.environ['LIBERO_ROOT'],'--harness-root',str(OFFICIAL),
            '--libero-config-dir',str(out/'libero-config'),'--output-dir',str(out),
            '--egl-device',os.environ['MUJOCO_EGL_DEVICE_ID'],'--mujoco-gl','egl'])
        built=env_server.build_libero_episode(args,out,lambda msg: None)
        record_start(built,out)
        self._built=built
        self._env=built.env;self._current_task_id=task_id
        self._start_sim=float(self._env.sim.data.time)
        self._steps_executed=0
        self._post_wait_hash=hashlib.sha256(self._env.get_sim_state().tobytes()).hexdigest()
        self._initial_success=bool(self._env.check_success())
        return self._env.env._get_observations(force_update=True)

    def make_obs(self,raw_obs,task):
        return native_observation(self._env,task['name'])


def native_observation(env,instruction):
    # The tool camera remains 512x512; VLA acquires its native 256x256 view from the same camera.
    orientation=IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    images={}
    for label,camera in [('agentview','agentview'),('wrist','robot0_eye_in_hand')]:
        frame=env.sim.render(width=256,height=256,camera_name=camera,depth=False)
        images[label]=preprocess_libero_image(frame[::orientation],256)
    return {'images':images,'task_description':instruction}
