"""Exact native failure history plus a verified prefix of a physical repair."""
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from rua_dualmode.sim.robotwin.collect import CAMERAS
from rua_dualmode.sim.robotwin.native_replay import reconstruct_training_prefix
from rua_dualmode.sim.robotwin.return_reentry import ROOT, camera_rgb, physical_vector


def construct(case):
    source=(ROOT/case["source_result"]).resolve()
    repair=json.loads(source.read_text())
    assert case["split"]=="training_diagnostic" and repair["kind"]=="D2" and repair["split"]=="train"
    assert repair["valid_success"] and repair["initial_counter"]>0
    verification=source.parent/"native_replay_verification/result.json"
    proof=json.loads(verification.read_text())
    assert proof["status"]=="completed" and proof["pass"]
    assert hashlib.sha256(source.read_bytes()).hexdigest()==case["repair_result_sha256"]
    assert hashlib.sha256(verification.read_bytes()).hexdigest()==case["repair_verification_sha256"]
    env,episode,checks=reconstruct_training_prefix(repair["source"],repair["replay_stop_step"])
    env.get_obs()  # Initial repair recorder observation, also for zero correction.
    count=case["correction_controls"]
    with h5py.File(source.parent/"trajectory.h5") as f:
        assert 0<=count<len(f["native_teacher_actions"])
        for action in f["native_teacher_actions"][:count]:
            env.get_obs();env.take_action(action);env.get_obs()
            assert not env.eval_success
        physical_error=float(np.abs(physical_vector(env)-f["physical_vector"][count]).max())
        rgb_error=max(int(np.abs(camera_rgb(env.now_obs)[c].astype(np.int16)-f["rgb/"+c][count].astype(np.int16)).max()) for c in CAMERAS)
    assert physical_error<=1e-6 and rgb_error==0,(physical_error,rgb_error)
    assert not env.check_success() and env.take_action_cnt==repair["initial_counter"]+count
    checks.update(correction_controls=count,return_counter=env.take_action_cnt,
        remaining_action_budget=env.step_lim-env.take_action_cnt,return_physical_error=physical_error,return_rgb_error=rgb_error,
        state_scope="reconstructed native controller state; no planner-internal-state equivalence claimed")
    return env,checks
