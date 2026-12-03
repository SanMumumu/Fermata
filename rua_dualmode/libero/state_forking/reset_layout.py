"""Verify static body layout at native reset before restoring it in another LIBERO frontend."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from rua_dualmode.libero.state_forking.native import World
from rua_dualmode.router.array_digest import digest


def body_names(model):
    return [mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,i) or '' for i in range(model.nbody)]


def verify(fork):
    target=fork.parent/'native_reset_layout.npz'
    with (fork.parent/'native_reset_layout.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if target.is_file():
            return
        meta=json.loads((fork/'fork.json').read_text())
        world=World.create(meta['suite'],meta['task_id'],meta['init'],meta['seed'])
        try:
            native=world.bench._env
            if hashlib.sha256(native.get_sim_state().tobytes()).hexdigest()!=meta['source']['archived_start_sha256']:
                raise ValueError('Native initializer cannot attest archived layout')
            model=native.sim.model._model
            arrays={k:np.array(getattr(model,k),copy=True) for k in ('body_pos','body_quat')}
            for f in fork.parent.glob('*/fork.json'):
                m=json.loads(f.read_text())
                if any(digest(a)!=m['host_signatures']['model/'+k] for k,a in arrays.items()):
                    raise ValueError(f'Body layout not static across reset and {f}')
            temp=target.with_suffix('.pending.npz')
            np.savez_compressed(temp,**arrays,names=body_names(model),parents=model.body_parentid)
            temp.replace(target)
        finally:
            world.close()


def install(env,fork):
    target=fork.parent/'native_reset_layout.npz'
    if not target.is_file():
        return
    meta=json.loads((fork/'fork.json').read_text())
    model=env.sim.model._model
    changed=False
    with np.load(target,allow_pickle=False) as data:
        if body_names(model)!=data['names'].tolist() or not np.array_equal(model.body_parentid,data['parents']):
            raise ValueError('Different body topology between simulation frontends')
        for key in ('body_pos','body_quat'):
            layout=data[key]
            if digest(layout)!=meta['host_signatures']['model/'+key]:
                raise ValueError('Unattested layout array')
            if not np.array_equal(getattr(model,key),layout):
                np.copyto(getattr(model,key),layout)
                changed=True
    if changed:
        env.sim.forward()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('fork',type=Path);verify(p.parse_args().fork.resolve())
