"""Host-side continuation from the live simulator after a forced option.

Both arms use this native policy client and render path. No snapshot reconstruction
is performed between the option and its continuation.
"""
from rua_dualmode.paths import CAPTAIN_ROOT, RUA_ROOT
import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def option_return(success, elapsed_s, wall_budget_s, time_weight):
    return float(success) - time_weight * min(1., elapsed_s / wall_budget_s)


def attach(built, recorder, out, config):
    spec=json.loads(config.read_text())
    launch=json.loads((Path(spec['service'])/'launch.json').read_text())
    if launch['backbone']!='OFT' or launch['instruct_reference'] or int(launch['act_port'])!=spec['act_port']:
        raise ValueError('Continuation must use the native head of the shared OFT service')
    adapter=Path(launch['adapter'])/'adapter_model.safetensors'
    if hashlib.sha256(adapter.read_bytes()).hexdigest()!=spec['adapter_sha256']:
        raise ValueError('Wrong dual-mode checkpoint')
    robot=built.adapter._require_robot()
    if robot._horizon!=spec['max_ticks']:
        raise ValueError('Simulator and return horizons differ')
    # The prefix/warmup already consumed simulator ticks. Both caps count forward
    # from the verified decision boundary, independently of this absolute clock.
    sim=built.env.env
    sim.horizon=sim.timestep+spec['max_ticks']
    robot._horizon=robot.simulation_steps+spec['max_ticks']
    (out/'fork_clock.json').write_text(json.dumps(dict(sim_t0=sim.timestep,sim_horizon=sim.horizon,
            robot_t0=robot.simulation_steps,robot_horizon=robot._horizon,remaining=spec['max_ticks']),indent=2)+'\n')
    if spec.get('coupling')=='physical-state-common-samples-v1':
        from rua_dualmode.libero.state_forking.coupled_native import Samples, state_key
        built.env._common_samples=Samples(config.parent/'common_samples')
        built.env._initial_option_key=state_key(built.env)
    built.env._option_robot=robot
    built.env._fork_return=(out,spec,built.task,recorder,time.monotonic())


async def native_phase(env, task, spec, max_ticks, deadline, proposal=None, before_chunk=None):
    from vla_eval.connection import Connection
    from rua_dualmode.libero.evaluation.paired_benchmark import native_observation
    ticks=calls=0
    predicate=bool(env.check_success())
    if predicate or max_ticks<=0 or time.monotonic()>=deadline:
        return ticks,calls,predicate
    with_timeout=max(.1,deadline-time.monotonic())
    async with Connection(f"ws://127.0.0.1:{spec['act_port']}",timeout=with_timeout,max_retries=1) as conn:
        await conn.start_episode({'task':{'name':task,'suite':spec['suite'],'task_id':spec['task_id'],'episode_idx':spec['init']}})
        while ticks<max_ticks and not predicate and time.monotonic()<deadline:
            if before_chunk is not None:
                before_chunk()
            public=native_observation(env,task)
            cache=getattr(env,'_common_samples',None)
            if cache is None:
                chunk=np.asarray((await conn.act(public))['actions'],dtype=np.float32)
            else:
                chunk,public=await cache.predict(conn,env,public)
            if chunk.shape!=(8,7) or not np.isfinite(chunk).all():
                raise ValueError('Invalid native chunk')
            if calls==0 and proposal is not None:
                np.savez_compressed(proposal,actions=chunk,**public['images'])
            calls+=1
            for action in chunk:
                if ticks>=max_ticks or time.monotonic()>=deadline:
                    break
                if not env._option_robot._step_action(action):
                    raise RuntimeError(f'Native control rejected: {env._option_robot._last_step_rejection}')
                ticks+=1
                predicate=bool(env.check_success())
                if predicate:
                    break
        await conn.end_episode({'steps':ticks,'metrics':{'success':predicate}})
    return ticks,calls,predicate


def score(env, first):
    out,spec,task,recorder,start=env._fork_return
    cap=spec['max_ticks']
    deadline=start+spec['max_wall_s']
    prior=len(recorder.commands)
    if first=='ACT':
        if prior:
            raise ValueError('Forced ACT arm has a nonempty prefix after the fork')
        first_ticks,first_calls,_=asyncio.run(native_phase(env,task,spec,min(8,cap),deadline,proposal=out/'public_proposal.npz'))
    elif first=='AGENT':
        first_ticks=prior
        first_calls=None
        if first_ticks>cap or not (out/'result.json').is_file():
            raise ValueError('Agent option exceeded the budget or failed to terminate normally')
    else:
        raise ValueError(first)
    prefix_goal=bool(env.check_success())
    prefix_wall=time.monotonic()-start
    before=hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
    cache=getattr(env,'_common_samples',None)
    if cache is not None:
        from rua_dualmode.libero.state_forking.coupled_native import state_key
        boundary_key=state_key(env)
    ticks,calls,goal=asyncio.run(native_phase(env,task,spec,cap-first_ticks,deadline))
    end=time.monotonic()-start
    if len(recorder.commands)!=first_ticks+ticks:
        raise ValueError('Missing or duplicated simulator ticks')
    result=dict(first=first,first_ticks=first_ticks,first_calls=first_calls,first_wall_s=prefix_wall,
        goal_before_suffix=prefix_goal,suffix_start_sha256=before,suffix_policy_sha256=spec['adapter_sha256'],
        suffix='OFT native 8-step chunk, adapter disabled, current public cameras',suffix_ticks=ticks,
        suffix_calls=calls,total_ticks=len(recorder.commands),wall_s=end,success=goal,max_ticks=cap,
        max_wall_s=spec['max_wall_s'],first_agent_request_cap=spec['agent_requests'],
        start=json.loads((out/'initial_physics.json').read_text())['state_sha256'],
        value=option_return(goal,end,spec['max_wall_s'],spec['time_weight']))
    if cache is not None:
        result.update(coupling=spec['coupling'],start_key=env._initial_option_key,suffix_start_key=boundary_key,
                      coupling_stats=cache.stats(),raw_wall_s=end,wall_s=end-cache.seconds)
        result['value']=option_return(goal,result['wall_s'],spec['max_wall_s'],spec['time_weight'])
    (out/'fork_return.json').write_text(json.dumps(result,indent=2)+'\n')


def install_agent_close():
    from captain_harness.server import env_server
    original=env_server.EpisodeServerState.close_env
    def close(state):
        try:
            if state.env is not None and hasattr(state.env,'_fork_return'):
                state.worker.submit(score,state.env,'AGENT').result()
        finally:
            original(state)
    env_server.EpisodeServerState.close_env=close


def forced_act(config,fork,out):
    from captain_harness.server import env_server
    from rua_dualmode.libero.evaluation.agent_record import ControlRecording
    from rua_dualmode.libero.evaluation.captain_server import record_start
    from rua_dualmode.libero.evaluation.native_start import calibrate_before_native_reset
    spec=json.loads(config.read_text())
    meta=json.loads((fork/'fork.json').read_text())
    if (meta['suite'],meta['task_id'],meta['init'])!=(spec['suite'],spec['task_id'],spec['init']):
        raise ValueError('Native fork identity mismatch')
    out.mkdir(parents=True,exist_ok=False)
    official=CAPTAIN_ROOT / 'harness'
    start_args=['--fresh-init-dir',meta['fresh_dir']] if meta.get('fresh_dir') else ['--init-state-index',str(spec['init'])]
    args=env_server.build_parser().parse_args(['--suite',spec['suite'],'--task_id'.replace('_', '-'),str(spec['task_id']),
        '--seed',str(meta['seed']),*start_args,'--horizon',str(spec['max_ticks']),
        '--harness-root',str(official),'--libero-checkout',os.environ['LIBERO_ROOT'],
        '--libero-config-dir',str(out/'libero-config'),'--output-dir',str(out),
        '--egl-device',os.environ['MUJOCO_EGL_DEVICE_ID'],'--mujoco-gl','egl'])
    calibrate_before_native_reset(fork)
    built=env_server.build_libero_episode(args,out,lambda msg:None)
    try:
        record_start(built,out)
        recorder=ControlRecording(built.env,out)
        try:
            attach(built,recorder,out,config)
            score(built.env,'ACT')
        finally:
            recorder.close()
    finally:
        built.env.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('config',type=Path);p.add_argument('fork',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();forced_act(a.config.resolve(),a.fork.resolve(),a.out.resolve())
