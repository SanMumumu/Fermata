"""Bounded single-instance SFT with exact supervision and a post-update ACT regression."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from rua_dualmode.server.dual_mode_policy import program_backbone
from rua_dualmode.training.causal_samples import CausalSamples


def regression_chunk(policy,source):
    torch.manual_seed(919)
    policy.framework.eval()
    obs={'images':{k:np.array(Image.open(source/f'{k}.png').convert('RGB')) for k in ('agentview','wrist')}}
    return policy.act(obs,json.loads((source/'probe.json').read_text())['instruction'])


def main(args):
    out=args.out
    out.mkdir(exist_ok=False,parents=True)
    torch.manual_seed(42)
    random.seed(42)
    if args.program_encoding:
        from rua_dualmode.training.episode_programs import EpisodePrograms
        data=EpisodePrograms(args.index,args.program_encoding)
        samples=data.selected() * args.epochs
    else:
        data=CausalSamples(args.index,compact=args.compact)
        samples=json.loads(args.samples_file.read_text()) if args.samples_file else data.select('train',args.steps,42)
    assert all(r['split']=='train' for r in samples)
    assert len(samples)==args.steps
    (out/'config.json').write_text(json.dumps(dict(backbone=args.backbone, epochs=args.epochs, steps=args.steps, seed=42,rank=args.rank,lr=args.lr,
         source=str(args.index.resolve()),init_adapter=str(args.init_adapter),compact=args.compact,program_encoding=args.program_encoding,optimizer='AdamW',batch_size=1,gradient_clip=1.0,
         targets='reasoning, visible content, Python cell and end token',sample_ids=samples),indent=2)+'\n')
    policy=program_backbone(args.backbone)
    probe=Path('runs/environment_32_02')
    original=None
    if args.backbone != 'Qwen':
        original=regression_chunk(policy,probe)
        np.save(out/'act_before.npy',original)
    torch.manual_seed(42)
    policy.attach_agent_adapter(path=args.init_adapter,rank=args.rank,trainable=True)
    model=policy.vlm.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    adapter_params=[p for p in model.parameters() if p.requires_grad]
    trainable=sum(p.numel() for p in adapter_params)
    optimizer=torch.optim.AdamW(adapter_params,lr=args.lr,weight_decay=0.01)
    @torch.no_grad()
    def score(label):
        model.eval()
        rows = []
        for entry in data.selected():
            features, prefix, labels = data.encode(entry, policy.vlm.processor)
            features = features.to('cuda')
            labels = labels.to('cuda').flatten()
            positions = torch.arange(prefix-1, features.input_ids.shape[1]-1, device='cuda')
            logits = model(**features, use_cache=False, logits_to_keep=positions).logits[0].float()
            rows.append(dict(**entry, tokens=len(labels), nll=float(F.cross_entropy(logits,labels)),
                             correct=int((logits.argmax(-1)==labels).sum()),
                             sequence_sha256=hashlib.sha256(features.input_ids.cpu().numpy().tobytes()).hexdigest()))
        (out/(label+'.json')).write_text(json.dumps(rows,indent=2)+'\n')
    if args.score_programs:
        score('fit_before')
    with (out/'steps.jsonl').open('x',buffering=1) as log:
        for i,entry in enumerate(samples,1):
            start=time.monotonic()
            batch,prefix,targets=data.encode(entry,policy.vlm.processor)
            batch=batch.to('cuda')
            targets=targets.to('cuda')
            model.train()
            # Only compute vocabulary logits for the positions with causal supervision.
            pos=torch.arange(prefix-1,batch.input_ids.shape[1]-1,device='cuda')
            logits=model(**batch,use_cache=False,logits_to_keep=pos).logits
            loss=F.cross_entropy(logits.float().reshape(-1,logits.shape[-1]),targets.flatten())
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(adapter_params,1.0,error_if_nonfinite=True)
            optimizer.step();optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            log.write(json.dumps(dict(step=i,loss=float(loss.detach()),grad_norm=float(grad),wall_s=time.monotonic()-start,
                trainable=trainable,prefix_tokens=prefix,target_tokens=targets.numel(),episode=entry['episode'],
                peak_memory=torch.cuda.max_memory_allocated()))+'\n')
    model.gradient_checkpointing_disable()
    model.eval()
    model.save_pretrained(out/'adapter',save_embedding_layers=False)
    if args.score_programs:
        score('fit_after')
    report=dict(trainable=trainable,steps=args.steps,
                adapter_sha256=hashlib.sha256((out/'adapter/adapter_model.safetensors').read_bytes()).hexdigest())
    if original is not None:
        after=regression_chunk(policy,probe)
        np.save(out/'act_after.npy',after)
        report.update(shape=list(after.shape),max_abs_diff=float(np.max(np.abs(after-original))),
                      exact_match=bool(np.array_equal(after,original)))
    (out/'regression.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
    if original is not None and not report['exact_match']:raise RuntimeError('ACT regression mismatch')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('index',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--backbone',choices=('PI','OFT','Qwen'),default='PI')
    p.add_argument('--epochs',type=int,default=1)
    p.add_argument('--score-programs',action='store_true')
    p.add_argument('--program-encoding',choices=['raw','xml'])
    p.add_argument('--samples-file',type=Path)
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--rank',type=int,default=16)
    p.add_argument('--init-adapter',type=Path);p.add_argument('--compact',action='store_true')
    p.add_argument('--lr',type=float,default=0.0001)
    main(p.parse_args())
