"""Publish native StarVLA predictions through vla-evaluation-harness."""

import argparse
import json
import hashlib
import random
from pathlib import Path
import time

import numpy as np
import torch
from vla_eval.model_servers.predict import PredictModelServer
from vla_eval.model_servers.serve import serve
from vla_eval.model_servers.starvla_local import StarVLALocalModelServer

from rua_dualmode.server.native_forward import native_actions
from rua_dualmode.server.dual_mode_policy import MODELS, StarVLAPolicy


class ReleaseServer(PredictModelServer):
    get_action_spec = StarVLALocalModelServer.get_action_spec
    get_observation_spec = StarVLALocalModelServer.get_observation_spec
    get_observation_params = StarVLALocalModelServer.get_observation_params

    def __init__(self, name, out, max_batch_size, adapter=None, paired_noise=False):
        super().__init__(chunk_size=None, max_batch_size=max_batch_size, max_wait_time=0.005)
        self.policy = StarVLAPolicy(name)
        architecture=self.policy.architecture()
        if adapter:self.policy.attach_agent_adapter(adapter)
        self.paired_noise=paired_noise
        self._episode_keys={}
        architecture.update(agent_adapter=str(adapter) if adapter else None,paired_noise=paired_noise)
        (out/'architecture.json').write_text(json.dumps(architecture, indent=2)+'\n')
        self.calls = (out/'chunks.jsonl').open('x', buffering=1)

    async def on_episode_start(self,config,ctx):
        await super().on_episode_start(config,ctx)
        if self.paired_noise:
            task=config['task']
            self._episode_keys[ctx.session_id,ctx.episode_id]=(task['suite'],task['task_id'],task['episode_idx'])

    async def on_episode_end(self,result,ctx):
        self._episode_keys.pop((ctx.session_id,ctx.episode_id),None)
        await super().on_episode_end(result,ctx)

    def get_capabilities(self):
        return {'action_chunks':True, 'action_chunk_size':8}

    def predict_batch(self, obs_batch, ctx_batch):
        t = time.monotonic()
        if self.paired_noise:
            assert len(ctx_batch)==1
            c=ctx_batch[0]
            key=(*self._episode_keys[c.session_id,c.episode_id],c.step)
            seed=int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:8],'little') % (2**63-1)
            with self.policy.mode_lock, torch.random.fork_rng(devices=[0]):
                torch.manual_seed(seed)
                chunks=self.policy.action_batch(obs_batch)
        else:
            chunks = self.policy.action_batch(obs_batch)
        actions = native_actions(chunks, len(ctx_batch))
        self.calls.write(json.dumps(dict(timestamp=time.time(), batch_size=len(ctx_batch),
                    latency_s=time.monotonic()-t, sessions=[{'sid':c.session_id,'eid':c.episode_id,
                    'step':c.step} for c in ctx_batch]))+'\n')
        return actions


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('model', choices=MODELS)
    parser.add_argument('port', type=int)
    parser.add_argument('out', type=Path)
    parser.add_argument('--max-batch-size', type=int, default=8)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--paired-noise',action='store_true')
    args = parser.parse_args()
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    args.out.mkdir(parents=True, exist_ok=False)
    serve(ReleaseServer(args.model,args.out,args.max_batch_size,args.adapter,args.paired_noise),'127.0.0.1',args.port)
