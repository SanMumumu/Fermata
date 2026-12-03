"""Persistent LIBERO decision-boundary snapshots restored by deterministic prefix replay.

The native initializer and action prefix reconstruct opaque simulator and Python objects.
The saved MuJoCo, controller/caches, RNG and public observation are checked before a
restored branch is returned. Only public() is suitable for a policy request.
"""
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np


from rua_dualmode.router.array_digest import digest


def put_numeric(target, key, value):
    """Numeric runtime fields only. Native handles and sensor callables are rebuilt on reset."""
    if isinstance(value, dict):
        for name, child in value.items():
            put_numeric(target, key + '/' + str(name), child)
    elif isinstance(value, (bool, int, float, np.number, np.ndarray, tuple, list)):
        try:
            a = np.asarray(value)
        except (TypeError, ValueError):
            return
        if a.dtype.kind in 'biufc':
            target[key] = a.copy()


def fields(target, prefix, obj):
    if obj is not None:
        for name, value in vars(obj).items():
            put_numeric(target, prefix + '/' + name, value)


class World:
    def __init__(self, bench, task, obs, seed):
        self.bench, self.task, self.obs, self.seed = bench, task, obs, seed
        self.history = []
        self.done = False
        self.reward = 0.0
        self.boundary_observations = [self.public()]

    @classmethod
    def create(cls, suite, task_id, init, seed=7):
        from rua_dualmode.libero.benchmark.libero_plus.config import require_legacy
        require_legacy()
        import torch
        from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        bench = LIBEROBenchmark(suite=suite, seed=seed, send_wrist_image=True)
        task = {**bench.get_tasks()[task_id], 'episode_idx': init}
        # The harness recording policy must never enter the model observation.
        from vla_eval.benchmarks.base import NullEpisodeRecorder
        bench._recorder = NullEpisodeRecorder()
        obs = bench.reset(task)
        return cls(bench, task, obs, seed)

    def step(self, action):
        if self.done:
            raise RuntimeError('Attempt to step a terminal branch')
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (7,) or not np.isfinite(a).all() or a[-1] not in (-1,1):
            raise ValueError('Expected a recorded native 7D action')
        result = self.bench.step({'actions': a})
        self.obs = result.obs
        self.done, self.reward = bool(result.done), float(result.reward)
        self.history.append(a.copy())
        if len(self.history)%8==0 and not self.done:
            self.boundary_observations.append(self.public())

    def public(self):
        obs = self.bench.make_obs(self.obs, self.task)
        return {'agentview': obs['images']['agentview'].copy(),
                'wrist': obs['images']['wrist'].copy(),
                'proprio': self.bench._proprio_state(self.obs).copy()}

    def public_history(self):
        return {k:np.stack([view[k] for view in self.boundary_observations])
                for k in ('agentview','wrist','proprio')}

    def model_xml(self):
        return self.bench._env.env.model.get_xml().encode()

    def engine(self):
        import mujoco
        return mujoco.__version__, int(mujoco.mjtState.mjSTATE_INTEGRATION)

    def host(self):
        import mujoco
        import torch
        wrapped = self.bench._env
        env, robot = wrapped.env, wrapped.robots[0]
        model, data = wrapped.sim.model._model, wrapped.sim.data._data
        flag = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(model,flag), dtype=np.float64)
        mujoco.mj_getState(model,data,state,flag)
        arrays = {'physics/integration':state,'physics/flattened':wrapped.get_sim_state().copy()}
        for key in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','site_pos','site_quat',
                    'cam_pos','cam_quat','eq_data'):
            put_numeric(arrays,'model/'+key,getattr(model,key,None))
        fields(arrays,'controller',robot.controller)
        for key in ('interpolator_pos','interpolator_ori'):
            fields(arrays,'controller/'+key,getattr(robot.controller,key,None))
        fields(arrays,'robot',robot)
        for key,value in vars(robot).items():
            if hasattr(value,'__dict__') and type(value).__module__=='robosuite.utils.buffers':
                fields(arrays,'robot/buffer/'+key,value)
        put_numeric(arrays,'gripper/current_action',robot.gripper.current_action)
        for key in ('cur_time','timestep','done','_obs_cache'):
            put_numeric(arrays,'env/'+key,getattr(env,key,None))
        for name,observable in env._observables.items():
            fields(arrays,'observable/'+name,observable)
        py = random.getstate()
        npr = np.random.get_state()
        arrays.update({'rng/python/version':np.array(py[0]),'rng/python/state':np.array(py[1],dtype=np.uint64),
            'rng/python/gauss':np.array([] if py[2] is None else [py[2]]),
            'rng/numpy/state':npr[1].copy(),'rng/numpy/position':np.array(npr[2]),
            'rng/numpy/has_gauss':np.array(npr[3]),'rng/numpy/gauss':np.array(npr[4]),
            'rng/torch_cpu':torch.get_rng_state().numpy().copy()})
        return arrays

    def signatures(self):
        return {'host':{k:digest(v) for k,v in self.host().items()},
                'public':{k:digest(v) for k,v in self.public().items()},
                'done':self.done, 'reward':self.reward}

    def close(self):
        self.bench.cleanup()


def freeze_boundary(world, source, *, context=None):
    """Copy the live decision boundary without disk I/O or another environment step."""
    if world.done or len(world.history) % 8:
        raise ValueError('Only nonterminal native chunk boundaries may be forked')
    host = world.host()
    visible = {name: array.copy() for name, array in world.public().items()}
    actions=np.asarray(world.history,dtype=np.float32).reshape(-1,7)
    past=world.public_history()
    xml=world.model_xml()
    meta={'suite':world.task['suite'],'task_id':world.task['task_id'],'init':world.task['episode_idx'],
          'seed':world.seed,'step':len(world.history),'instruction':world.task['name'],
          'control_hz':world.bench._env.env.control_freq,'mujoco_version':world.engine()[0],
          'mujoco_state_flag':world.engine()[1],
          'source':source,
          'reconstruction':'fresh native reset, same warmup, replay prior actions, verify boundary before continuation',
          'scope':'native ACT chunk boundary. Archived remote policy RNG and live Python worker variables are unavailable.'}
    if context is not None:
        meta['context'] = context
    return meta, host, visible, actions, past, xml


def write_boundary(snapshot, path):
    meta, host, visible, actions, past, xml = snapshot
    path.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(path/'host.npz',**host)
    np.savez_compressed(path/'public.npz',**visible)
    np.save(path/'actions_before_boundary.npy',actions)
    np.savez_compressed(path/'prior_decision_views.npz',**past)
    (path/'model.xml').write_bytes(xml)
    meta = {**meta, 'causal_history_sha256': digest(actions), 'model_xml_sha256': hashlib.sha256(xml).hexdigest(),
            'past_view_signatures':{k:digest(v) for k,v in past.items()},
            'host_signatures':{k:digest(v) for k,v in host.items()},
            'public_signatures':{k:digest(v) for k,v in visible.items()}}
    (path/'fork.json').write_text(json.dumps(meta,indent=2)+'\n')


def write_fork(world, path, source, *, context=None):
    write_boundary(freeze_boundary(world, source, context=context),path)


def restore(path, compare=None, *, world_factory=None):
    meta=json.loads((path/'fork.json').read_text())
    if 'context' in meta and world_factory is None:
        raise ValueError('Fork requires its benchmark-specific factory')
    history=np.load(path/'actions_before_boundary.npy',allow_pickle=False)
    if history.shape!=(meta['step'],7) or digest(history)!=meta['causal_history_sha256']:
        raise ValueError('Damaged causal action history')
    world = (world_factory(meta) if world_factory is not None else
             World.create(meta['suite'],meta['task_id'],meta['init'],meta['seed']))
    try:
        if (world.task['suite'], world.task['task_id'], world.task['episode_idx'], world.seed,
            world.bench._env.env.control_freq) != (meta['suite'], meta['task_id'], meta['init'], meta['seed'], meta['control_hz']):
            raise ValueError('Fork task, seed or control frequency mismatch')
        if world.engine() != (meta['mujoco_version'], meta['mujoco_state_flag']):
            raise ValueError('Simulator version or integration flag mismatch')
        if hashlib.sha256((path/'model.xml').read_bytes()).hexdigest()!=meta['model_xml_sha256']:
            raise ValueError('Damaged stored model XML')
        rebuilt_xml=world.model_xml()
        if hashlib.sha256(rebuilt_xml).hexdigest()!=meta['model_xml_sha256']:
            raise ValueError('Native initializer rebuilt a different model XML')
        for action in history:world.step(action)
        for group,current,file,signature in [
                ('history',world.public_history(),'prior_decision_views.npz','past_view_signatures'),
                ('host',world.host(),'host.npz','host_signatures'),
                ('public',world.public(),'public.npz','public_signatures')]:
            expected=meta[signature]
            with np.load(path/file,allow_pickle=False) as saved:
                if set(saved.files)!=set(expected) or set(current)!=set(expected):
                    raise ValueError('Unexpected field inventory for '+group)
                for k,h in expected.items():
                    old=saved[k];new=current[k]
                    if digest(old)!=h or old.dtype!=new.dtype or old.shape!=new.shape:
                        raise ValueError('Damaged data or shape/dtype mismatch: '+group+'/'+k)
                    if digest(new)!=h:
                        if compare is None:
                            raise ValueError('Reconstructed value differs: '+group+'/'+k)
                        compare(group,k,old,new)
        if world.task['name']!=meta['instruction'] or world.done:
            raise ValueError('Task/terminal status mismatch')
        return world
    except BaseException:
        world.close()
        raise


def restore_public_start(path, *, world_factory=None, audit_path=None):
    """Restore measured public views at the decision boundary; subsequent frames come from MuJoCo.

    The strict restore remains available. This variant accepts only one-LSB differences
    in RGB bytes, verifies the archived fields first, and never bridges a physics,
    timing, proprioception or controller discrepancy.
    """
    image_cache={
        'env/_obs_cache/agentview_image','env/_obs_cache/robot0_eye_in_hand_image',
        'observable/agentview_image/_current_observed_value',
        'observable/robot0_eye_in_hand_image/_current_observed_value'}
    differences = []
    def require_visual_only(group,key,old,new):
        public_rgb=group in ('public','history') and key in ('agentview','wrist')
        cached_rgb=group=='host' and key in image_cache
        if not (public_rgb or cached_rgb) or old.dtype!=np.uint8:
            raise ValueError('Cannot restore differing non-image field '+group+'/'+key)
        delta = np.abs(old.astype(np.int16)-new.astype(np.int16))
        differences.append({"group":group,"field":key,"changed_values":int(np.count_nonzero(delta)),
                            "max_lsb":int(delta.max())})
        if delta.max()>1:
            raise ValueError('Fresh renderer differs from archived public frame by more than one LSB')
    w=restore(path,compare=require_visual_only,world_factory=world_factory)
    def record():
        if audit_path:
            Path(audit_path).write_text(json.dumps({"all_fields_and_histories_exact_after_restore":True,
                                                   "renderer_differences":differences},indent=2))
    if not differences:
        record()
        return w
    try:
        env=w.bench._env.env
        with np.load(path/'host.npz',allow_pickle=False) as h, np.load(path/'public.npz',allow_pickle=False) as pub:
            for camera,key in [('agentview','agentview_image'),('wrist','robot0_eye_in_hand_image')]:
                w.obs[key]=np.ascontiguousarray(pub[camera][::-1,::-1])
                env._obs_cache[key]=h['env/_obs_cache/'+key].copy()
                env._observables[key]._current_observed_value=h['observable/'+key+'/_current_observed_value'].copy()
        with np.load(path/'prior_decision_views.npz',allow_pickle=False) as archive:
            stored={k:archive[k] for k in archive.files}
            w.boundary_observations=[{k:value[i].copy() for k,value in stored.items()}
                                     for i in range(len(stored['proprio']))]
        meta=json.loads((path/'fork.json').read_text())
        sig=w.signatures()
        assert sig['host']==meta['host_signatures'] and sig['public']==meta['public_signatures']
        assert {k:digest(v) for k,v in w.public_history().items()}==meta['past_view_signatures']
        record()
        return w
    except BaseException:
        w.close()
        raise
