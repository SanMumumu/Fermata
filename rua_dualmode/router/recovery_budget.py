"""Compare native OFT continuation and CaPtain takeover at the same post-fork tick budget."""

import argparse
import asyncio
import json
from pathlib import Path
import time

import numpy as np
from vla_eval.connection import Connection
from rua_dualmode.libero.state_forking.native import restore_public_start


async def evaluate(study, key, port):
    fork=study/'forks'/key/'80'
    agent=study/('captain_'+key)
    episode=json.loads((agent/'episode_result.json').read_text())
    meta=json.loads((fork/'fork.json').read_text())
    if episode['termination_reason']=='infrastructure_error':
        raise ValueError('Unscorable CaPtain episode')
    with np.load(agent/'native_actions.npz',allow_pickle=False) as a:
        actions=a['actions']
    source=json.loads((fork.parent/'source.json').read_text())
    remaining=source['replayed_steps']-meta['step']
    w=restore_public_start(fork)
    try:
        if not np.array_equal(np.load(agent/'initial_physics.npy'),w.bench._env.get_sim_state()):
            raise ValueError('Physical handoff mismatch')
        checks={r['environment_step']:r['success'] for r in map(json.loads,(agent/'hidden_success_audit.jsonl').open())
                if r['success'] is not None and r['error'] is None}
        agent_hits=[]
        replay_mismatch=None
        for tick,action in enumerate(actions,1):
            w.bench._env.step(action.tolist())
            success=bool(w.bench._env.check_success())
            if tick in checks and checks[tick]!=success:
                replay_mismatch=tick
                break
            if success:
                agent_hits.append(tick)
        if replay_mismatch is None and bool(w.bench._env.check_success())!=episode['host_final_success']:
            replay_mismatch=len(actions)
    finally:
        w.close()
    w=restore_public_start(fork)
    try:
        task={k:v for k,v in w.task.items() if isinstance(v,(str,int,float,bool))}
        async with Connection(f'ws://127.0.0.1:{port}',timeout=120) as conn:
            await conn.start_episode({'task':task})
            begin=time.monotonic()
            ticks=calls=0
            first_oft=None
            native=[]
            budget=max(len(actions),remaining)
            while ticks<budget and first_oft is None:
                obs=w.bench.make_obs(w.obs,w.task)
                chunk=np.asarray((await conn.act(obs))['actions'],dtype=np.float32)
                if chunk.shape!=(8,7) or not np.isfinite(chunk).all():
                    raise ValueError('Malformed native OFT chunk')
                calls+=1
                for action in chunk:
                    w.step(action)
                    native.append(action)
                    ticks+=1
                    if w.done:
                        if not w.bench._env.check_success():
                            raise RuntimeError('Unexpected non-goal termination')
                        first_oft=ticks
                    if first_oft is not None or ticks>=budget:
                        break
            wall=time.monotonic()-begin
            await conn.end_episode({'steps':ticks,'metrics':{'success':first_oft is not None}})
        np.save(agent/'matched_oft_actions.npy',native)
        first_agent=agent_hits[0] if agent_hits and replay_mismatch is None else None
        result=dict(source=key,fork=meta['step'],archived_remaining=remaining,archived_oft_success=source['archived_success'],
                    captain_final_success=episode['host_final_success'],captain_strict=bool(episode['agent_finished'] and episode['host_final_success']),
                    captain_first_goal_tick=first_agent,captain_ticks=len(actions),captain_wall_s=episode['wall_time_s'],
                    live_oft_first_goal_tick=first_oft,live_oft_ticks=ticks,live_oft_chunks=calls,live_oft_wall_s=wall,
                    matched_budget_ticks=len(actions),live_oft_at_matched_budget=first_oft is not None and first_oft<=len(actions),
                    captain_ever_at_original_budget=(first_agent is not None and first_agent<=remaining) if replay_mismatch is None else (any(t<=remaining for t in agent_hits) if replay_mismatch>remaining else None),
                    captain_replay_mismatch_tick=replay_mismatch,
                    captain_first_observed_goal_boundary=next((tick for tick in sorted(checks) if checks[tick]),None),
                    oft_ever_at_original_budget=first_oft is not None and first_oft<=remaining,
                    captain_verified_audit_ticks=sum(replay_mismatch is None or tick<replay_mismatch for tick in checks))
        (agent/'budget_comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        print(result,flush=True)
    finally:
        w.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('study',type=Path);p.add_argument('key');p.add_argument('port',type=int)
    a=p.parse_args();asyncio.run(evaluate(a.study,a.key,a.port))
