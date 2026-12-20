"""Image-wise metrics and paired nonparametric bootstrap of intact examination groups."""
import numpy as np
import torch
import pandas as pd

SEEDS=(2026,2027,2028)
KEYS=['accuracy','precision','recall','iou','dice']
def stats(p,y):
    assert p.shape==y.shape and p.shape[1:]==(1,224,224)
    assert torch.isfinite(p).all() and (p>=0).all() and (p<=1).all()
    a=p>=.5
    b=y.bool()
    n=224**2
    axes=(1,2,3)
    tp=(a&b).sum(axes).double()
    ps=a.sum(axes)
    ys=b.sum(axes)
    assert ys.min()>0
    return pd.DataFrame(dict(tp=tp.cpu().numpy(),predicted_pixels=ps.cpu().numpy(),target_pixels=ys.cpu().numpy(),
        accuracy=(1-(ps+ys-2*tp)/n).cpu().numpy(),precision=(tp/ps.clamp_min(1)).cpu().numpy(),
        recall=(tp/ys).cpu().numpy(),iou=(tp/(ps+ys-tp)).cpu().numpy(),dice=(2*tp/(ps+ys)).cpu().numpy()))
def summary(frame):
    assert set(frame.seed)==set(SEEDS)
    assert all(len(v)==v.id.nunique()==1044 and v.group.nunique()==524 for _,v in frame.groupby('seed'))
    assert frame.groupby('group').fold.nunique().max()==1
    byseed=frame.groupby('seed')[KEYS].mean()
    return {k:dict(mean=float(byseed[k].mean()),sd=float(byseed[k].std()),seeds=byseed[k].tolist()) for k in KEYS}
def paired(frame,control,ensemble=False):
    merged=frame.merge(control,on=['id','group','fold','seed','target_pixels'],validate='one_to_one',suffixes=('','_ref'))
    assert len(merged)==len(frame)==len(control)==(1044 if ensemble else 3132)
    assert merged.groupby('id').seed.nunique().min()==(1 if ensemble else 3)
    scores=merged[['dice','iou']].to_numpy()
    delta=scores-merged[['dice_ref','iou_ref']].to_numpy()
    group=pd.factorize(merged.group)[0]
    n=group.max()+1
    assert n==524
    counts=np.bincount(group)
    totals=np.zeros((n,4))
    np.add.at(totals,group,np.column_stack([scores,delta]))
    idx=np.random.default_rng(20261126).integers(n,size=(5000,n))
    boot=totals[idx].sum(1)/counts[idx].sum(1)[:,None]
    intervals=np.quantile(boot,[.025,.975],axis=0)
    return {k:dict(delta=float(delta[:,j].mean()),delta_ci=intervals[:,j+2].tolist(),
                   ci=intervals[:,j].tolist()) for j,k in enumerate(('dice','iou'))}
def passed(contrast):
    return all(contrast[k]['delta']>.03 and contrast[k]['delta_ci'][0]>0 for k in ('dice','iou'))

