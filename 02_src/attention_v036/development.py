"""Validation-only assessment of a frozen classifier with local pair matching."""
from extract import env,torch,json,inputs,path,folder,RUN,HERE,SPECS,EXPORT
from correspondence import describe,design,fit,apply,MODES
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.special import logit
import os
import time

STRENGTHS=(0.25,0.5,1.0)


def load(scope,s,f):
    p=path(scope,s,f)
    meta=json.loads(p.with_suffix('.json').read_text())
    assert env.sha(p)==meta['sha'] and env.sha(HERE/'extract.py')==meta['source']
    assert meta['checkpoint']==env.sha(folder(scope,s,f)/'model.pt')
    z=torch.load(p,map_location='cpu',weights_only=True)
    _,cases=inputs(scope)
    rows=cases.set_index('case_id').loc[z['ids']].reset_index()
    pair=rows.set_index('case_id').index.get_indexer(z['pairs']['ids'])
    assert len(set(pair))==415 and pair.min()>=0
    parts=env.partition(rows,f)
    splits=[d.index.to_numpy() for d in parts]
    return rows,z['prob'].double().numpy(),pair,describe(z['pairs']),splits


def scores(y,p):
    return [float(roc_auc_score(y,p)),float(average_precision_score(y,p))]


def setup_fit(rows,base,pair,splits):
    tr,va,_=splits
    train=np.flatnonzero(np.isin(pair,tr))
    valid=np.intersect1d(va,pair)
    y=rows.binary_label.to_numpy()
    sd=logit(np.clip(base[pair[train]],1e-6,1-1e-6)).std()
    return train,valid,y,sd


def validation(scope,s,f):
    rows,base,pair,features,splits=load(scope,s,f)
    train,valid,y,sd=setup_fit(rows,base,pair,splits)
    prior=json.loads((folder(scope,s,f)/'train_metrics.json').read_text())
    va=splits[1]
    assert abs(roc_auc_score(y[va],base[va])-prior['validation']['AUROC'])<1e-7
    out={'base':scores(y[valid],base[valid])}
    for mode in MODES:
        beta=fit(features,mode,train,y[pair[train]])
        adjustment=design(features,mode,train)@beta
        for strength in STRENGTHS:
            p=apply(base,pair,adjustment,sd*strength)
            out[mode+'_'+str(strength)]=scores(y[valid],p[valid])
    return out


def run():
    os.umask(0o077)
    torch.set_num_threads(2)
    for scope in ('all','pair'):
        group=[]
        for tag,s,f in SPECS:
            if tag!=scope:
                continue
            deadline=time.monotonic()+1800
            while not path(tag,s,f).with_suffix('.json').exists():
                if time.monotonic()>deadline:
                    raise TimeoutError("Missing features")
                time.sleep(3)
            result=validation(scope,s,f)
            group.append(result)
            print(scope,s,f,flush=True)
        avg={k:np.mean([v[k] for v in group],axis=0).tolist() for k in group[0]}
        print(json.dumps(avg),flush=True)
        env.save(EXPORT/(scope+'_validation.json'),dict(validation_only=True,mean=avg,folds=group))


if __name__=='__main__':
    run()
