"""Per-examination correspondence and ridge-regularized residual classifier."""
import numpy as np
import torch
from torch.nn import functional as F
from scipy.special import expit, logit

MODES = ('uniform','local','extent','joint')


def normalized(w):
    return w/w.sum(-1,keepdim=True).clamp_min(1e-8)


def match(local,cell,heat):
    """A row and a column softmax must agree on a match. No cross-case keys."""
    x=F.normalize(local.float(),dim=-1)
    xy=torch.stack([cell//4,cell%4],dim=-1).float()
    d2=(xy[:,0,:,None]-xy[:,1,None,:]).square().sum(-1)
    cosine=x[:,0] @ x[:,1].transpose(1,2)
    logits=8*cosine-d2/4
    mutual=logits.softmax(-1)*logits.softmax(-2)
    prior=0.05+heat.float()
    score=mutual*prior[:,0,:,None]*prior[:,1,None,:]
    return score/score.sum((1,2),keepdim=True).clamp_min(1e-9)


def describe(p):
    x=F.normalize(p['local'].float(),dim=-1)
    conf=p['patch_heat'].float()
    w=match(x,p['cell'],conf)
    wa,wb=w.sum(2),w.sum(1)
    a=(x[:,0]*wa[...,None]).sum(1)
    b=(x[:,1]*wb[...,None]).sum(1)
    diff=(w[...,None]*(x[:,0,:,None]-x[:,1,None,:]).abs()).sum((1,2))
    # A control uses exactly the same descriptors, with equal pair weights.
    plain=torch.cat([x[:,0].mean(1),x[:,1].mean(1),
                     (x[:,0,:,None]-x[:,1,None,:]).abs().mean((1,2))],1)
    local=torch.cat([a,b,diff],1)
    heat=p['heat'].float().view(-1,2,7,7)
    avg=heat.mean((2,3))
    peak=heat.amax((2,3))
    weight=normalized(heat.flatten(2)+1e-6)
    entropy=-(weight*weight.log()).sum(2)
    margin=(heat[:,:,:,1:]-heat[:,:,:,:-1]).abs().mean((2,3))
    pooled=torch.stack([(wa*conf[:,0]).sum(1),(wb*conf[:,1]).sum(1)],1)
    size=heat.std((2,3))
    extent=torch.cat([avg,peak,entropy,margin,pooled,size,avg.prod(1,keepdim=True).sqrt(),
                      (pooled[:,0]-pooled[:,1]).abs()[:,None],w.amax((1,2))[:,None]],1)
    deep=F.normalize(p['deep'].float(),dim=-1)
    roi=(deep*weight[...,None]).sum(2)
    deepdiff=torch.cat([roi[:,0],roi[:,1],(roi[:,0]-roi[:,1]).abs()],1)
    return {k:v.numpy().astype(float) for k,v in
            dict(plain=plain,local=local,extent=extent,deep=deepdiff).items()}


def blocks(mode):
    return {'uniform':['plain'],'local':['local'],'extent':['extent'],
            'joint':['local','extent','deep'],
            'equal':['plain','equal_extent','deep'],
            'color':['color'],
            'joint_color':['local','extent','deep','color'],
            'equal_color':['plain','equal_extent','deep','color']}[mode]


def design(features,mode,train):
    parts=[]
    for key in blocks(mode):
        x=features[key]
        center=x[train].mean(0)
        sd=x[train].std(0)
        z=np.clip((x-center)/np.maximum(sd,1e-6),-4,4)
        parts.append(z/np.sqrt(x.shape[1]))
    return np.concatenate(parts,axis=1)/np.sqrt(len(parts))


def fit(features,mode,train,y):
    x=design(features,mode,train)
    xt=x[train]
    centered=y-y.mean()
    # Kernel ridge in the linear feature space. Only training outcomes are consumed.
    alpha=np.linalg.solve(xt@xt.T+10*np.eye(len(xt)),centered)
    beta=xt.T@alpha
    scale=max((xt@beta).std(),1e-6)
    return beta/scale


def apply(base,pair_index,adjustment,strength):
    out=base.copy()
    if strength:
        old=logit(np.clip(base[pair_index],1e-6,1-1e-6))
        out[pair_index]=expit(old+strength*adjustment.clip(-3,3))
    return out
