"""Create or validate a native fork; only the validation harness reads the future suffix."""
from rua_dualmode.paths import RUA_ROOT, RUN_DIR

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from rua_dualmode.libero.state_forking.native import World, restore, write_fork


ROOT=RUA_ROOT


def dump(p,v):
    p.write_text(json.dumps(v,indent=2)+'\n')


def source_rows(c):
    path=RUN_DIR/c['run']
    matches=[r for r in map(json.loads,(path/'verified_episodes.jsonl').open())
             if (r['suite'],r['task'],r['init'])==(c['suite'],c['task'],c['init'])]
    if len(matches)!=1:raise ValueError('Expected exactly one verified source episode')
    r=matches[0]
    with sqlite3.connect('file:'+str((path/r['db']).resolve())+'?mode=ro',uri=True) as db:
        steps=[json.loads(s[0]) for s in db.execute(
            'select fields from step_rows where sid=? and eid=? order by step_id',(r['sid'],r['eid']))]
    assert len(steps)==r['steps']
    return r,steps


def capture(c,out):
    ref,steps=source_rows(c)
    world=World.create(c['suite'],c['task'],c['init'])
    dest=out/'forks'/c['key'];dest.mkdir(parents=True)
    checks=out/'checks'/c['key'];checks.mkdir(parents=True)
    start=time.monotonic();requested={int(v):'fixed' for v in c['fixed']}
    assert all(t%8==0 and t+16<=len(steps) for t in requested)
    active={};recorded_views={};error=0.;first_subgoal=None
    try:
        actual=hashlib.sha256(world.bench._env.get_sim_state().tobytes()).hexdigest()
        assert actual==ref['initial_post_wait_sha256'],(c['key'],'archived initial state mismatch')
        host=world.bench._env.env
        goals=host.parsed_problem['goal_state']
        previous=[bool(host._eval_predicate(g)) for g in goals]
        for t,row in enumerate(steps,1):
            world.step(row['action'])
            error=max(error,float(np.abs(world.public()['proprio']-np.asarray(row['state'])).max()))
            assert world.done==bool(row['done']) and world.reward==row['reward'],(c['key'],t)
            if c.get('first_subgoal') and first_subgoal is None:
                now=[bool(host._eval_predicate(g)) for g in goals]
                if any(v and not old for v,old in zip(now,previous)) and not all(now):
                    first_subgoal=t
                    boundary=8*((t+7)//8)
                    if boundary+16<=len(steps):requested[boundary]='first satisfied subgoal'
                previous=now
            live=[k for k in active if k<t<=k+16]
            if live:
                sig=world.signatures()
                pub=world.public()
                for k in live:
                    active[k].append(sig);recorded_views[k].append(pub)
            if t in requested:
                write_fork(world,dest/str(t),dict(run=c['run'],sid=ref['sid'],eid=ref['eid'],selection=requested[t],
                    archived_start_sha256=ref['initial_post_wait_sha256']))
                active[t]=[];recorded_views[t]=[world.public()]
        assert world.done==ref['success'] and error<=1e-5,(c['key'],'source fidelity',error)
        for t,signatures in active.items():
            assert len(signatures)==16
            reference=checks/str(t);reference.mkdir()
            actions=np.asarray([row['action'] for row in steps[t:t+16]],dtype=np.float32)
            np.save(reference/'suffix.npy',actions)
            np.savez_compressed(reference/'reference_public.npz',
                **{key:np.stack([v[key] for v in recorded_views[t]]) for key in recorded_views[t][0]})
            dump(reference/'expected.json',signatures)
        result={'source':c,'archived_success':ref['success'],'replayed_steps':len(steps),
                'max_source_proprio_error':error,'first_subgoal_step':first_subgoal,
                'forks':sorted(active),'capture_wall_s':time.monotonic()-start}
        dump(dest/'source.json',result)
        return result
    finally:world.close()


def verify(fork,check,diverge):
    before=time.monotonic()
    w=restore(fork)
    ready=time.monotonic()
    actions=np.load(check/'suffix.npy',allow_pickle=False);expected=json.loads((check/'expected.json').read_text())
    try:
        if diverge:
            # Sensitivity control only. No alternative policy, oracle goal, or mode-return label.
            alt=actions[0].copy()
            alt[0]=np.clip(alt[0]+(-.5 if alt[0]>0 else .5),-1,1)
            w.step(alt)
            actual=w.signatures()
            assert actual['host']['physics/integration']!=expected[0]['host']['physics/integration']
            assert actual['public']['proprio']!=expected[0]['public']['proprio']
        else:
            for j,(action,ref) in enumerate(zip(actions,expected),1):
                w.step(action);actual=w.signatures()
                if actual!=ref:
                    mismatches={group:[k for k in ref[group] if ref[group][k]!=actual[group].get(k)]
                                for group in ('host','public')}
                    raise ValueError((j,'suffix mismatch',mismatches))
        result={'fork':str(fork),'verified_control_steps':0 if diverge else len(actions),
                'sensitivity_check':diverge,'restore_wall_s':ready-before,'suffix_wall_s':time.monotonic()-ready}
        dump(check/('sensitivity.json' if diverge else 'verified.json'),result)
        print(result,flush=True)
    finally:w.close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='mode',required=True)
    create=sub.add_parser('capture');create.add_argument('config',type=Path);create.add_argument('out',type=Path);create.add_argument('--source')
    verify_p=sub.add_parser('verify');verify_p.add_argument('fork',type=Path);verify_p.add_argument('check',type=Path)
    verify_p.add_argument('--diverge',action='store_true')
    a=p.parse_args()
    if a.mode=='capture':
        for source in json.loads(a.config.read_text())['states']:
            if a.source is None or a.source==source['key']:print(capture(source,a.out),flush=True)
    else:verify(a.fork,a.check,a.diverge)
