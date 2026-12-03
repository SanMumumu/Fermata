"""Fit the AGENT-minus-ACT return using only information available before dispatch."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def features(task, prior, chunk, step):
    chunk=np.asarray(chunk,dtype=np.float64)
    if chunk.shape!=(8,7):
        raise ValueError('Expected a tentative native chunk')
    s=np.asarray(prior['proprio'],dtype=np.float64)
    if len(s)==0 or s.shape[1:]!=(8,):
        raise ValueError('Missing measured proprioception')
    parts=[chunk.flatten(),s[-1],np.array([np.log1p(step)/5.])]
    offsets=(1,4,8)
    for back in offsets:
        start=max(0,len(s)-1-back)
        window=s[start:]
        parts.append(s[-1]-s[start])
        parts.append(np.array([np.linalg.norm(np.diff(window[:,:3],axis=0),axis=1).sum(),
                               np.ptp(window[:,2]),len(window)/float(back+1)]))
    for camera in ('agentview','wrist'):
        frames=prior[camera]
        frame=np.asarray(frames[-1],dtype=np.float32)/255.
        h,w,_=frame.shape
        tile=frame.reshape(4,h//4,4,w//4,3).mean(axis=(1,3))
        parts.append(tile.flatten())
        for back in offsets:
            old=np.asarray(frames[max(0,len(frames)-1-back)],dtype=np.float32)/255.
            parts.append(np.mean(np.abs(frame-old),axis=(0,1)))
    words=np.zeros(32)
    for word in re.findall(r'[a-z]+',task.lower()):
        b=hashlib.blake2b(word.encode(),digest_size=2).digest()
        words[b[0]%32]+=1. if b[1]&1 else -1.
    parts.append(words/max(1.,np.linalg.norm(words)))
    result=np.concatenate(parts)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite selector inputs')
    return result


def read_pairs(folder):
    seen=set()
    samples=[]
    specs=set()
    from rua_dualmode.router.array_digest import digest
    cohort=json.loads((folder/'cohort.json').read_text())
    exclusion=folder/'exclusions.json'
    excluded={r['key'] for r in json.loads(exclusion.read_text())} if exclusion.exists() else set()
    for case in cohort:
        if case['key'] in excluded:
            continue
        file=folder/case['folder']/'pair.json'
        record=json.loads(file.read_text())
        cfg=json.loads((file.parent/'config.json').read_text())
        mode=record['results']
        spec=(cfg['adapter_sha256'],cfg['agent_requests'],cfg['max_ticks'],cfg['max_wall_s'],cfg['time_weight'])
        if cfg.get('coupling')!='physical-state-common-samples-v1' or any(r.get('coupling')!=cfg['coupling'] for r in mode.values()):
            raise ValueError('Uncoupled pilot returns are not training labels')
        specs.add(spec)
        key=tuple(record['case'])
        if key in seen:
            raise ValueError(f'Duplicate development fork {key}')
        seen.add(key)
        if any(r['start']!=record['state_sha256'] or r['suffix_policy_sha256']!=spec[0] for r in mode.values()):
            raise ValueError('Mismatched state or continuation')
        fork=Path(cfg['fork'])
        meta=json.loads((fork/'fork.json').read_text())
        with np.load(fork/'prior_decision_views.npz',allow_pickle=False) as raw, np.load(file.parent/'ACT/public_proposal.npz',allow_pickle=False) as prop:
            history={k:raw[k] for k in raw.files}
            if {k:digest(v) for k,v in history.items()}!=meta['past_view_signatures']:
                raise ValueError('Damaged causal history')
            if len(history['proprio'])!=meta['step']//8+1 or meta['step']!=key[-1]:
                raise ValueError('Invalid history length at fork')
            prior={k:v[-9:].copy() for k,v in history.items()}
            for k in ('agentview','wrist'):
                prior[k][-1]=prop[k]
            x=features(meta['instruction'],prior,prop['actions'],meta['step'])
        samples.append((key,x,mode['AGENT']['value'],mode['ACT']['value']))
    if len(specs)!=1:
        raise ValueError('Expected return pairs from one frozen protocol and checkpoint')
    return samples,next(iter(specs))


def regress(x,y,weights,alpha):
    weights=weights/np.sum(weights)
    mu=np.average(x,axis=0,weights=weights)
    sigma=np.maximum(np.sqrt(np.average((x-mu)**2,axis=0,weights=weights)),.02)
    a=np.clip((x-mu)/sigma,-4.,4.)/np.sqrt(x.shape[1])
    intercept=np.average(y,weights=weights)
    p=np.sqrt(weights*len(y))
    center=np.average(a,axis=0,weights=weights)
    design=p[:,None]*(a-center)
    # Solve the smaller Gram matrix rather than a parameter-dimensional inverse.
    dual=np.linalg.solve(design@design.T+alpha*np.eye(len(y)),p*(y-intercept))
    coef=design.T@dual
    return dict(mean=mu.tolist(),scale=sigma.tolist(),w=coef.tolist(),bias=float(intercept-center@coef))


def advantage(model,x):
    a=(np.asarray(x)-model['mean'])/model['scale']
    return np.clip(a,-4.,4.)@model['w']/np.sqrt(a.shape[-1])+model['bias']


def fit(folder,out):
    samples,spec=read_pairs(folder)
    x=np.stack([r[1] for r in samples])
    q_agent,q_act=np.array([(r[2],r[3]) for r in samples]).T
    y=q_agent-q_act
    groups=[r[0][:3] for r in samples]
    cohort=sorted(set(groups))
    if len(cohort)<2:
        raise ValueError('Grouped validation needs at least two independent source episodes')
    counts=Counter(groups)
    weights=np.array([1/counts[g] for g in groups])
    # Deterministic whole-episode folds; only training rows set scaling or coefficients.
    folds=min(5,len(cohort))
    assignment={g:i%folds for i,g in enumerate(sorted(cohort,key=lambda v:hashlib.sha256(repr(v).encode()).digest()))}
    mask=np.array([assignment[g] for g in groups])
    trials=[]
    for alpha in (.1,1.,10.,100.):
        pred=np.zeros(len(y))
        for k in range(folds):
            keep=mask!=k
            m=regress(x[keep],y[keep],weights[keep],alpha)
            pred[~keep]=advantage(m,x[~keep])
        trials.append((float(np.average(np.where(pred>0,q_agent,q_act),weights=weights)),alpha,pred))
    score,alpha,pred=max(trials,key=lambda a:(a[0],a[1]))
    model=regress(x,y,weights,alpha)
    model.update(adapter_sha256=spec[0],agent_requests=spec[1],max_ticks=spec[2],max_wall_s=spec[3],
                 time_weight=spec[4],alpha=alpha,feature_version=1,return_target='R_AGENT - R_ACT',
                 source_pairs=[list(r[0]) for r in samples])
    out.mkdir(parents=True,exist_ok=False)
    model['return_files_sha256']={str(f.relative_to(folder)):hashlib.sha256(f.read_bytes()).hexdigest()
                                  for f in sorted(folder.glob('*/pair.json'))}
    temp=out/'selector.pending'
    temp.write_text(json.dumps(model,indent=2)+'\n')
    temp.replace(out/'selector.json')
    report=dict(pairs=len(y),source_episodes=len(cohort),positive_advantages=int((y>0).sum()),
                grouped_validation_return=score,always_act=float(np.average(q_act,weights=weights)),
                always_agent=float(np.average(q_agent,weights=weights)),
                grouped_choices_agent=int((pred>0).sum()),folds=folds,alpha=alpha)
    (out/'fit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pairs',type=Path);p.add_argument('out',type=Path);a=p.parse_args();fit(a.pairs,a.out)
