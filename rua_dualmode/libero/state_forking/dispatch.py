"""Online option dispatch in one live CaPtain environment using public pre-decision data."""
import asyncio
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import secrets
import time

import numpy as np


def decision_history(views):
    """Last nine public decision views in temporal order, shared with Plus."""
    recent = list(views)[-9:]
    return {k: [v[k] for v in recent] for k in ("agentview", "wrist", "proprio")}


class Dispatch:
    def __init__(self,built,recording,out,config):
        from vla_eval.benchmarks.libero.benchmark import LIBEROBenchmark
        self.cfg=json.loads(config.read_text())
        cfg=self.cfg
        service=json.loads((Path(cfg['service'])/'launch.json').read_text())
        marker=json.loads((Path(service['adapter'])/'retention.json').read_text())
        if (service['backbone']!='OFT' or service['instruct_reference'] or not marker['exact_match'] or
                marker['adapter_sha256']!=cfg['adapter_sha256'] or int(service['act_port'])!=cfg['act_port']):
            raise ValueError('Router and dual-service checkpoint mismatch')
        self.cache=None
        if cfg.get('stratum'):
            from rua_dualmode.libero.state_forking.coupled_native import Samples
            self.cache=Samples(out.parent.parent/'native_common_samples')
            info=self.cache.path/'policy_identity.json'
            identity={'adapter_sha256':cfg['adapter_sha256'],'case':cfg['name']}
            if info.exists() and json.loads(info.read_text())!=identity:
                raise ValueError('Evaluation cache belongs to a different case or policy')
            if not info.exists():
                info.write_text(json.dumps(identity)+'\n')
        self.out=out
        self.model=None
        if cfg['mode'] in ('selector','selector_tail'):
            self.model=json.loads(Path(cfg['selector']).read_text())
            for field in ('agent_requests','max_ticks','max_wall_s','adapter_sha256'):
                if self.model[field]!=cfg[field]:
                    raise ValueError('Selector protocol mismatch: '+field)
        if cfg['mode'] not in ('ACT','AGENT','selector','selector_tail','fixed'):
            raise ValueError('Unknown routing policy')
        self.env,self.robot,self.task=built.env,built.adapter._require_robot(),built.task
        from rua_dualmode.libero.state_forking.coupled_native import state_key
        if self.env.check_success():
            raise ValueError('Evaluation start is already terminal')
        (out/'mode_start.json').write_text(json.dumps({'state_key':state_key(self.env),'initial_goal':False})+'\n')
        self.recorder=recording
        self.env.env.horizon=self.env.env.timestep+cfg['max_ticks']
        self.robot._horizon=self.robot.simulation_steps+cfg['max_ticks']
        self.proprio=LIBEROBenchmark(suite=cfg['suite'])._proprio_state
        self.views=deque(maxlen=9)
        self.last_view_tick=-1
        self.after_agent=False
        self.last_option=None
        self.decisions=0
        self.log=(out/'mode_decisions.jsonl').open('x',buffering=1)
        self.started=time.monotonic()
        if self.model is not None:
            self.capture(self.robot._current_observation(),0)
            recording.on_tick=self.capture_interval

    def close_tail(self,state):
        if self.cfg['mode']!='selector_tail':
            return
        from rua_dualmode.router.common_suffix import native_phase
        initial_goal=bool(self.env.check_success())
        start_ticks=len(self.recorder.commands)
        cfg=self.cfg
        ticks=calls=0
        goal=initial_goal
        if self.after_agent and not initial_goal:
            # An accepted finish ends the program option. The compound policy
            # still gets the same native continuation used for the return labels.
            self.env._option_robot=self.robot
            if self.cache is not None:self.env._common_samples=self.cache
            remain=max(0,cfg['max_ticks']-start_ticks)
            deadline=min(state.deadline_monotonic,self.started+cfg['max_wall_s'])
            spec=dict(act_port=cfg['act_port'],suite=cfg['suite'],task_id=cfg['task'],init=cfg['init'])
            def record():
                self.decisions+=1
                self.log.write(json.dumps(dict(index=self.decisions,phase_start_tick=len(self.recorder.commands),
                    option='ACT',continuation=True,elapsed_s=time.monotonic()-self.started))+'\n')
            ticks,calls,goal=asyncio.run(native_phase(self.env,self.task,spec,remain,deadline,before_chunk=record))
        (self.out/'tail_outcome.json').write_text(json.dumps(dict(goal_at_driver_finalization=initial_goal,success=goal,
            native_ticks_after_program_finalization=ticks,native_calls_after_program_finalization=calls,
            total_ticks=len(self.recorder.commands)),indent=2)+'\n')

    def report(self):
        stats=self.cache.stats() if self.cache is not None else None
        (self.out/'native_sample_summary.json').write_text(json.dumps(dict(coupling='physical-state-common-samples-v1' if self.cache else None,
              samples=stats,physical_ticks=len(self.recorder.commands)),indent=2)+'\n')

    def verified_first_view(self,public):
        # Reinstall the original public render only with matching complete state,
        # camera setup and independently matched higher-resolution sensor evidence.
        proof_file=self.out.parent.parent/'public_reset_proof.json'
        if not self.cache or not proof_file.exists() or self.decisions or self.recorder.commands:
            return public
        from PIL import Image
        from rua_dualmode.libero.state_forking.coupled_native import state_key
        from rua_dualmode.router.array_digest import digest
        proof=json.loads(proof_file.read_text())
        reference=Path(proof['reference_episode'])
        key=state_key(self.env)
        if key!=proof['state_key'] or key!=json.loads((reference/'mode_start.json').read_text())['state_key']:
            raise ValueError('Reset witness has different physics/controller')
        evidence={'public_512':{},'native_256':{}}
        for k in ('head','wrist'):
            loc=Path('workspace/images')/f'obs_000_{k}.png'
            with Image.open(reference/loc) as a, Image.open(self.out/loc) as b:
                x=np.asarray(a.convert('RGB'));y=np.asarray(b.convert('RGB'))
            if x.shape!=(512,512,3) or y.shape!=x.shape or digest(x)!=proof['public_sensor_sha256'][k]:
                raise ValueError('Invalid high-resolution public reset witness')
            delta=np.abs(x.astype(np.int16)-y.astype(np.int16))
            if delta.max()>1:
                raise ValueError('Independent high-resolution sensors disagree')
            evidence['public_512'][k]=dict(max=int(delta.max()),changed=int(np.count_nonzero(delta)))
        with np.load(self.cache.path/(key+'.npz'),allow_pickle=False) as cached:
            canonical={k:cached[k] for k in ('agentview','wrist')}
        for k,img in canonical.items():
            now=public['images'][k]
            if img.shape!=now.shape or digest(img)!=proof['native_public_sha256'][k]:
                raise ValueError('Invalid canonical reset view')
            delta=np.abs(img.astype(np.int16)-now.astype(np.int16))
            if delta.max()>2 or (delta>1).mean()>.001:
                raise ValueError('Native rerender discrepancy exceeds the documented sparse reset discrepancy')
            evidence['native_256'][k]=dict(max=int(delta.max()),changed=int(np.count_nonzero(delta)),above_one=int((delta>1).sum()))
        (self.out/'reset_view_attestation.json').write_text(json.dumps(dict(state_key=key,measurements=evidence,
                 canonical_input_sha256=proof['native_public_sha256']),indent=2)+'\n')
        return {**public,'images':canonical}

    def view(self,obs):
        from rua_dualmode.libero.evaluation.paired_benchmark import native_observation
        pub=native_observation(self.env,self.task)['images']
        return dict(**pub,proprio=self.proprio(obs))

    def capture(self,obs,tick):
        self.views.append(self.view(obs))
        self.last_view_tick=tick

    def capture_interval(self,obs,tick):
        if tick%8==0:
            self.capture(obs,tick)

    def end(self,state,reason):
        if not state.finished:
            state._finish_impl('mode dispatch: '+reason,source='driver')
        self.log.write(json.dumps(dict(end=reason,ticks=len(self.recorder.commands),
            elapsed_s=time.monotonic()-self.started))+'\n')
        return {'finished':True}

    async def decide(self,state):
        from rua_dualmode.libero.evaluation.paired_benchmark import native_observation
        from rua_dualmode.router.selector import advantage, features
        from vla_eval.connection import Connection
        cfg=self.cfg
        conn=None
        try:
            while True:
                tick=len(self.recorder.commands)
                if state.finished:
                    return {'finished':True}
                if self.env.check_success():
                    return self.end(state,'task predicate')
                if tick>=cfg['max_ticks'] or time.monotonic()>=min(state.deadline_monotonic,self.started+cfg['max_wall_s']):
                    return self.end(state,'budget')
                mode=cfg['mode']
                selecting=self.model is not None
                if mode=='selector_tail' and self.after_agent:
                    mode='ACT'
                    selecting=False
                if mode=='fixed':
                    mode='AGENT' if self.decisions%5==4 else 'ACT'
                estimated=None
                if mode!='AGENT':
                    if conn is None:
                        conn=Connection(f"ws://127.0.0.1:{cfg['act_port']}",timeout=120,max_retries=1)
                        await conn.connect()
                        await conn.start_episode({'task':{'suite':cfg['suite'],'task_id':cfg['task'],'episode_idx':cfg['init'],'name':self.task}})
                    if selecting:
                        if self.last_view_tick!=tick:
                            self.capture(self.robot._current_observation(),tick)
                        images={k:self.views[-1][k] for k in ('agentview','wrist')}
                        observation={'images':images,'task_description':self.task}
                    else:
                        observation=native_observation(self.env,self.task)
                    if self.cache is not None:
                        observation=self.verified_first_view(observation)
                        chunk,canonical=await self.cache.predict(conn,self.env,observation)
                        if selecting:
                            self.views[-1].update(canonical['images'])
                    else:
                        result=await conn.act(observation)
                        chunk=np.asarray(result['actions'],dtype=np.float32)
                    if chunk.shape!=(8,7) or not np.isfinite(chunk).all():
                        raise ValueError('Invalid native proposal')
                    if selecting:
                        prior=decision_history(self.views)
                        estimated=float(advantage(self.model,features(self.task,prior,chunk,tick)))
                        mode='AGENT' if estimated>0 else 'ACT'
                self.decisions+=1
                self.log.write(json.dumps(dict(index=self.decisions,phase_start_tick=tick,option=mode,
                              predicted_advantage=estimated,elapsed_s=time.monotonic()-self.started))+'\n')
                old=self.last_option
                self.last_option=mode
                if mode=='AGENT':
                    self.after_agent=True
                    if cfg['mode']=='selector_tail':
                        self.recorder.on_tick=None
                    if old=='ACT':
                        handoff=state._handoff_impl()
                        if not handoff['ok']:
                            raise RuntimeError('Agent observation handoff failed')
                        return {'finished':False,'images':handoff['images']}
                    return {'finished':False}
                for action in chunk:
                    if len(self.recorder.commands)>=cfg['max_ticks'] or time.monotonic()>=state.deadline_monotonic:
                        break
                    if not self.robot._step_action(action):
                        return self.end(state,'native action rejected: '+str(self.robot._last_step_rejection))
                    if self.env.check_success():
                        return self.end(state,'task predicate')
        finally:
            if conn is not None:
                await conn.end_episode({'steps':len(self.recorder.commands),'metrics':{}})
                await conn.close()


def install_server():
    from captain_harness.server import env_server
    old_close=env_server.EpisodeServerState.close_env
    def close(state):
        if state.env is not None and hasattr(state.env,'_online_dispatch'):
            state.worker.submit(state.env._online_dispatch.close_tail,state).result()
            state.env._online_dispatch.report()
        old_close(state)
    env_server.EpisodeServerState.close_env=close
    original=env_server.EpisodeHandler.do_POST
    def post(handler):
        if handler.path!='/mode_dispatch':
            return original(handler)
        state=handler.state
        payload=handler._read_json()
        if not isinstance(payload,dict) or not secrets.compare_digest(str(payload.get('token') or ''),state.driver_token):
            return handler._send(403,{'error':'forbidden'})
        def run():
            return asyncio.run(state.env._online_dispatch.decide(state))
        try:
            result=state.worker.submit(run).result()
        except Exception as err:
            state.log('mode dispatch failed: '+repr(err))
            return handler._send(500,{'error':'mode dispatch failed'})
        handler._send(200,result)
    env_server.EpisodeHandler.do_POST=post


def install_loop(module,repl_class,config):
    from captain_harness.react.loop import LoopResult
    from captain_harness.server.episode_launch import http_json
    from captain_harness.server.python_session import handoff_message
    cfg=json.loads(config.read_text())
    class Terminal(Exception):
        pass
    class RoutedLoop(module.Loop):
        def run(self):
            info=json.loads((self.output_dir.parent/'server.json').read_text())
            grant_until=1
            completed=0
            def select(loop,index):
                nonlocal grant_until,completed
                completed=index-1
                if index<grant_until:
                    return
                resp=http_json(info['url']+'/mode_dispatch','POST',{'token':info['driver_token']},timeout=cfg['max_wall_s']+30)
                if resp['finished']:
                    raise Terminal()
                if resp.get('images'):
                    # Replace stale initial frames with the new public frames and start a clean
                    # Python session. The simulator, controller, clock and remaining budgets persist.
                    frames=[Path(r['path']) for r in resp['images']]
                    fresh=handoff_message(frames,requests=self.max_requests-index+1,budget={})
                    items=deepcopy(self._initial_items)
                    for item in items:
                        if item.get('role')=='user' and isinstance(item.get('content'),list):
                            item['content']=[p for p in item['content'] if p.get('type')!='input_image']
                    self.reset_history(items+[fresh])
                    repl_class.current.close()
                    repl_class.current.start()
                grant_until=index+cfg['agent_requests']
            self.before_request=select
            try:
                return super().run()
            except Terminal:
                audit=self.output_dir/'tool_audit.jsonl'
                calls=sum(json.loads(line).get('type')=='outer_start' for line in audit.open()) if audit.exists() else 0
                return LoopResult('stopped',completed,calls,dict(self.usage_total),None,'environment terminal at dispatch')
    module.Loop=RoutedLoop
