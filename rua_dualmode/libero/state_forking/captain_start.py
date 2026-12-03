"""Replay a checked OFT action prefix before giving the first observation to CaPtain."""
import json
import hashlib
from pathlib import Path

import mujoco
import numpy as np


def replay_prefix(env, obs, path, seed):
    meta = json.loads((path / 'fork.json').read_text())
    if seed != meta['seed'] or meta['mujoco_version'] != mujoco.__version__:
        raise ValueError('Fork identity or MuJoCo version mismatch')
    state_hash = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
    if state_hash != meta['source']['archived_start_sha256']:
        raise ValueError(f'Native reset differs from the archived OFT start: {state_hash}')
    from rua_dualmode.libero.state_forking.native import digest
    actions = np.load(path / 'actions_before_boundary.npy', allow_pickle=False)
    if actions.shape != (meta['step'], 7) or digest(actions) != meta['causal_history_sha256']:
        raise ValueError('Corrupt OFT prefix')
    for action in actions:
        obs, reward, done, _ = env.step(action.tolist())
        if done or reward:
            raise ValueError('Archived OFT prefix reached a terminal state')
    model, data = env.sim.model._model, env.sim.data._data
    integration = np.empty(mujoco.mj_stateSize(model, meta['mujoco_state_flag']))
    mujoco.mj_getState(model, data, integration, meta['mujoco_state_flag'])
    actual = {'physics/integration': integration, 'physics/flattened': env.get_sim_state(),
              'gripper/current_action': env.robots[0].gripper.current_action}
    from rua_dualmode.libero.state_forking.native import fields, put_numeric
    controller = env.robots[0].controller
    fields(actual, 'controller', controller)
    for name in ('interpolator_pos','interpolator_ori'):
        fields(actual, 'controller/'+name, getattr(controller, name, None))
    for key in meta['host_signatures']:
        if key.startswith('model/'):
            put_numeric(actual, key, getattr(model, key.split('/',1)[1]))
    required = {k for k in meta['host_signatures'] if k.startswith(('physics/', 'controller/', 'gripper/', 'model/'))}
    mismatches = [k for k in sorted(required) if k not in actual or digest(actual[k]) != meta['host_signatures'][k]]
    if mismatches:
        raise ValueError(f'CaPtain fork differs from OFT in {mismatches}')
    return obs
