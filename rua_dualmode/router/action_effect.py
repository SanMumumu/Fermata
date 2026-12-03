"""Measure whether observed EGL variation changes a native PI chunk under paired flow noise."""

import argparse
import hashlib
import json
import subprocess
import threading
from pathlib import Path
import time

import numpy as np
import torch

from rua_dualmode.server.dual_mode_policy import StarVLAPolicy
from vla_eval.model_servers.starvla_local import libero_actions, libero_examples


def run(study):
    physics=json.loads((study/'audit.json').read_text())
    assert all(v['nonvisual_fields_bit_exact'] for v in physics['verified'])
    policy=StarVLAPolicy('PI')
    policy.framework.eval()
    output=study/'pi_action_effect.jsonl'
    rows=[]
    with output.open('x',buffering=1) as log:
        for measured in physics['verified']:
            fork=Path(measured['fork'])
            meta=json.loads((fork/'fork.json').read_text())
            check=study/'checks'/fork.parent.name/fork.name
            expected=json.loads((check/'expected.json').read_text())
            with np.load(check/'reference_public.npz',allow_pickle=False) as original, np.load(
                         check/'restored_public.npz',allow_pickle=False) as restored:
                for offset in (0,8,16):
                    if offset and expected[offset-1]['done']:continue
                    seed=int.from_bytes(hashlib.sha256(f'{fork.parent.name}/{meta["step"]}/{offset}'.encode()).digest()[:4],'little')
                    predictions=[];processed=[];views=[];begin=time.monotonic()
                    for data in [original,restored]:
                        obs={'images':{k:data[k][offset] for k in ('agentview','wrist')},'task_description':meta['instruction']}
                        views.append(np.stack(list(obs['images'].values())))
                        processed.append(np.stack([np.asarray(im) for im in libero_examples([obs])[0]['image']]))
                        torch.manual_seed(seed)
                        predictions.append(policy.act(obs,meta['instruction'],[]))
                    native=libero_actions(np.stack(predictions))
                    row={'source':fork.parent.name,'step':meta['step'],'continuation_offset':offset,'seed':seed,
                         'different_rgb_channels':int(np.count_nonzero(views[0]!=views[1])),
                         'different_channels_after_resize':int(np.count_nonzero(processed[0]!=processed[1])),
                         'max_abs_chunk_diff':float(np.max(np.abs(predictions[0]-predictions[1]))),
                         'native_chunk_equal':bool(np.array_equal(native[0]['actions'],native[1]['actions'])),
                         'elapsed_s':time.monotonic()-begin}
                    rows.append(row);log.write(json.dumps(row)+'\n')
    summary={'tested_boundaries':len(rows),'rgb_identical':sum(not x['different_rgb_channels'] for x in rows),
             'resized_identical':sum(not x['different_channels_after_resize'] for x in rows),
             'native_chunks_identical':sum(x['native_chunk_equal'] for x in rows),
             'largest_chunk_difference':max(x['max_abs_chunk_diff'] for x in rows),
             'scope':'One prespecified common flow noise per recovered decision. No branch selection or RL.'}
    (study/'pi_action_effect.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);study=p.parse_args().study.resolve()
    stopped=threading.Event()
    def sample():
        with (study/'policy_gpu.jsonl').open('x',buffering=1) as f:
            while not stopped.is_set():
                begin=time.monotonic()
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                    '--format=csv,noheader,nounits'],text=True).splitlines()
                procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                    '--format=csv,noheader,nounits'],text=True).splitlines()
                trace=study/'pi_action_effect.jsonl'
                completed=0 if not trace.exists() else len(trace.read_text().splitlines())
                f.write(json.dumps({'time':time.time(),'gpu':gpu,'processes':procs,'paired_inferences':completed})+'\n')
                stopped.wait(max(0,5-(time.monotonic()-begin)))
    sampler=threading.Thread(target=sample);sampler.start()
    try:run(study)
    finally:stopped.set();sampler.join()
