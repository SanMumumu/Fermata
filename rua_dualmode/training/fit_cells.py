"""Distributed OFT adapter SFT on executable CaPtain cells with held-out fresh seeds."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from rua_dualmode.libero.agent_harness.cell_view import load_images, system_prompt
from rua_dualmode.libero.agent_harness.program_wire import PYTHON_OPEN, PYTHON_CLOSE
from rua_dualmode.server.dual_mode_policy import program_backbone
from rua_dualmode.training.agent_lora import regression_chunk


def encode(row, processor, image_root, device):
    header={'role':'system','content':[{'type':'text','text':system_prompt(row['system'])}]}
    history=[header]+[dict(m) for m in row['history']]
    chat=load_images(history,image_root)
    batch=processor.apply_chat_template(chat, tokenize=True, return_tensors='pt',
            return_dict=True, add_generation_prompt=True).to(device)
    def tokens(text):
        return processor.tokenizer.encode(text,add_special_tokens=False,return_tensors='pt').to(device)
    prefix=torch.cat((batch.input_ids,tokens(PYTHON_OPEN)),dim=1)
    labels=tokens(row['code']+PYTHON_CLOSE+'<|im_end|>')
    batch['input_ids']=torch.cat((prefix,labels),dim=1)
    batch['attention_mask']=torch.ones_like(batch.input_ids)
    pos=torch.arange(prefix.shape[1]-1,batch.input_ids.shape[1]-1,device=device)
    return batch,pos,labels.flatten()


def run(opts):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    if not dist.is_initialized():
        dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size()
    torch.manual_seed(42)
    if rank==0:
        opts.out.mkdir(parents=True,exist_ok=False)
        config={k:str(v) if isinstance(v,Path) else v for k,v in vars(opts).items()}
        config.update(world=world,global_batch=world,seed=42,lr=opts.lr,
                source_hashes={s:hashlib.sha256((opts.data/s).read_bytes()).hexdigest()
                    for s in ('manifest.json','train.jsonl','validation.jsonl')})
        (opts.out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    dist.barrier()
    rows=lambda split:[json.loads(line) for line in (opts.data/(split+'.jsonl')).open()]
    train,valid=rows('train'),rows('validation')
    manifest=json.loads((opts.data/'manifest.json').read_text())
    image_root=Path(manifest.get('image_root',Path(manifest['source']).parent.parent))
    policy=program_backbone(opts.backbone)
    probe=Path('runs/environment_32_02')
    before=regression_chunk(policy,probe) if rank==0 and opts.backbone=='OFT' else None
    policy.attach_agent_adapter(path=opts.init,rank=32,trainable=True)
    model=policy.vlm.model
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    ddp=DistributedDataParallel(model,device_ids=[local],broadcast_buffers=False)
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=opts.lr,weight_decay=0.01)
    def predict(net,row):
        batch,pos,labels=encode(row,policy.vlm.processor,image_root,local)
        logits=net(**batch,use_cache=False,logits_to_keep=pos).logits[0].float()
        return F.cross_entropy(logits,labels), (logits.argmax(-1)==labels).sum(),len(labels)
    @torch.no_grad()
    def validation(step):
        model.eval()
        totals=torch.zeros(3,device=local,dtype=torch.float64)
        for row in valid[rank::world]:
            loss,hits,n=predict(model,row)
            totals+=torch.stack((loss*n,hits,torch.tensor(n,device=local))).double()
        dist.all_reduce(totals)
        if rank==0:
            nll,hits,n=totals.cpu().tolist()
            with (opts.out/'validation.jsonl').open('a') as f:
                f.write(json.dumps(dict(step=step,token_nll=nll/n,token_accuracy=hits/n,tokens=int(n)))+'\n')
        model.train()
    def save(step):
        if rank==0:
            folder=opts.out/f'pending_{step}'
            model.save_pretrained(folder,save_embedding_layers=False)
            report={'step':step,'backbone':opts.backbone,
                    'adapter_sha256':hashlib.sha256((folder/'adapter_model.safetensors').read_bytes()).hexdigest()}
            if before is not None:
                after=regression_chunk(policy,probe)
                report.update(act_shape=list(after.shape),exact_match=bool(np.array_equal(before,after)),
                              max_abs_diff=float(np.abs(before-after).max()))
                if not report['exact_match']:
                    raise RuntimeError('Disabled adapter changed native ACT output')
            (folder/'retention.json').write_text(json.dumps(report,indent=2)+'\n')
            folder.rename(opts.out/f'step_{step}')
            model.train()
        dist.barrier()
    validation(0)
    steps=math.ceil(len(train)/world)
    for step in range(1,steps+1):
        start=(step-1)*world
        index=start+rank
        active=min(world,len(train)-start)
        row=train[min(index,len(train)-1)]
        t=time.monotonic()
        loss,hits,count=predict(ddp,row)
        warm=min(step/24,1.)
        for group in optimizer.param_groups:
            group['lr']=opts.lr*warm*(0.25+0.75*(1+math.cos(math.pi*step/steps))/2)
        scale=world/active if index<len(train) else 0.
        (loss*scale).backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with (opts.out/f'rank{rank}.jsonl').open('a') as f:
            f.write(json.dumps(dict(step=step,weighted_sample=index<len(train),episode=row['episode'],call_id=row['call_id'],loss=float(loss.detach()),
                correct=int(hits),tokens=count,grad=float(grad),wall_s=time.monotonic()-t))+'\n')
        if step in {max(1,steps//4),steps//2,steps}:
            validation(step)
            save(step)
    dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('data',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--backbone',choices=('OFT','Qwen'),default='OFT')
    p.add_argument('--init',type=Path);p.add_argument('--lr',type=float,default=0.0001)
    run(p.parse_args())
