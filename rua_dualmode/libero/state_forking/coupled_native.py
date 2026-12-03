"""Common native policy samples for physically identical states in a paired rollout."""
from rua_dualmode.router.array_digest import group_digest
import time

import numpy as np
from rua_dualmode.libero.state_forking.native import fields, put_numeric


def state_key(env):
    import mujoco
    model,data=env.sim.model._model,env.sim.data._data
    flag=mujoco.mjtState.mjSTATE_INTEGRATION
    state=np.empty(mujoco.mj_stateSize(model,flag),dtype=np.float64)
    mujoco.mj_getState(model,data,state,flag)
    robot=env.robots[0]
    arrays={'integration':state,'gripper':np.asarray(robot.gripper.current_action)}
    fields(arrays,'controller',robot.controller)
    for key in ('interpolator_ori','interpolator_pos'):
        fields(arrays,key,getattr(robot.controller,key,None))
    for key in ('body_pos','body_quat','geom_pos','geom_quat','geom_rgba','site_pos','site_quat','cam_pos','cam_quat','eq_data'):
        put_numeric(arrays,key,getattr(model,key))
    return group_digest(arrays)


class Samples:
    def __init__(self,path):
        self.path=path
        self.path.mkdir(exist_ok=True)
        self.seconds=0.
        self.reused=0
        self.created=0
        self.max_pixel_delta=0
        self.max_reinfer_error=0.

    async def predict(self,conn,env,public):
        begin=time.monotonic()
        name=self.path/(state_key(env)+'.npz')
        cached=None
        if name.is_file():
            with np.load(name,allow_pickle=False) as old:
                prior={k:old[k] for k in ('agentview','wrist')}
                cached=old['actions']
            delta=max(int(np.abs(prior[k].astype(np.int16)-public['images'][k]).max()) for k in prior)
            if delta>1:
                raise ValueError(f'Identical physical state has RGB discrepancy of {delta} levels')
            self.max_pixel_delta=max(self.max_pixel_delta,delta)
            public={**public,'images':prior}
        self.seconds+=time.monotonic()-begin
        # Both arms pay for a genuine forward on the same public inputs. Reuse
        # the first sample to couple any kernel/model randomness across arms.
        fresh=np.asarray((await conn.act(public))['actions'],dtype=np.float32)
        begin=time.monotonic()
        if fresh.shape!=(8,7) or not np.isfinite(fresh).all():
            raise ValueError('Malformed native proposal')
        if cached is None:
            np.savez_compressed(name,**public['images'],actions=fresh)
            self.created+=1
            chunk=fresh
        else:
            self.reused+=1
            self.max_reinfer_error=max(self.max_reinfer_error,float(np.abs(cached-fresh).max()))
            chunk=cached
        self.seconds+=time.monotonic()-begin
        return chunk,public

    def stats(self):
        return dict(created=self.created,reused=self.reused,max_pixel_delta=self.max_pixel_delta,
                    max_reinfer_error=self.max_reinfer_error,audit_overhead_s=self.seconds)


class CommonChunks:
    """Couple genuine proposals across arms only at identical physical and public states."""
    def __init__(self):
        self.samples = {}
        self.reused = 0

    def __call__(self, world, observation, fresh):
        key = (world.physics_key(), world.spec.identity, group_digest(observation.public()))
        if key not in self.samples:
            self.samples[key] = fresh.copy()
        else:
            self.reused += 1
        return self.samples[key].copy()
