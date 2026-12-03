"""Public pre-action features and the small, independently versioned selector used for physical options."""
from __future__ import annotations

import hashlib
import numpy as np


def feature_vector(fork, instruction):
    """Only public camera/proprio history and already executed controls enter a decision."""
    with np.load(fork/"prior_decision_views.npz",allow_pickle=False) as data:
        features=[]
        for name in ("agentview","wrist"):
            current=data[name][-1].astype(np.float64)/255.
            old=data[name][max(0,len(data[name])-3)].astype(np.float64)/255.
            for image in (current,np.abs(current-old)):
                h,w,_=image.shape
                features.extend(image.reshape(4,h//4,4,w//4,3).mean((1,3)).ravel())
        proprio=np.asarray(data["proprio"],dtype=float)
        features.extend(proprio[-1]);features.extend(proprio[-1]-proprio[max(0,len(proprio)-3)])
    actions=np.load(fork/"actions_before_boundary.npy",allow_pickle=False)
    features.extend(np.mean(actions[-16:],axis=0) if len(actions) else [0.]*7)
    features.extend(actions[-1] if len(actions) else [0.]*7)
    words=np.zeros(16)
    for word in instruction.lower().split():
        idx=int.from_bytes(hashlib.sha256(word.encode()).digest()[:2],"big")
        words[idx%16]+=1 if idx%32<16 else -1
    features.extend(words/max(1.,np.linalg.norm(words)))
    features.append(1.)
    return np.asarray(features,dtype=np.float64)


def probability(w,x):
    logit=float(np.clip(np.dot(w,x),-30,30))
    return 1./(1.+np.exp(-logit))


def costed_return(row,wall_weight=.05,charge=.005):
    return float(row["success"])-wall_weight*float(row["wall_s"])/600.-charge*int(row["arm"]=="A4")


def update(weights,features,takeover,advantage,lr=.04):
    """On-policy Bernoulli REINFORCE with a live, action-independent counterfactual mean as baseline."""
    x=np.asarray(features)
    p=probability(weights,x)
    return weights+lr*(int(takeover)-p)*float(advantage)*x/max(1.,np.linalg.norm(x))


def fit_initial(xs,labels):
    # Small supervised warm start. A low prior avoids switching on every state.
    w=np.zeros(len(xs[0]));w[-1]=-1.8
    for _ in range(25):
        grad=np.zeros_like(w)
        for x,y in zip(xs,labels):
            grad+=(float(y)-probability(w,x))*x/max(1.,np.linalg.norm(x))
        w+=.25*grad/len(xs)
    return w
