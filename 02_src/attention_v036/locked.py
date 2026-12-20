"""Freeze all fold-specific residual heads before scoring any held-out outcome."""
import os
import json
from pathlib import Path
from extract import torch,env,SPECS,path,RUN,HERE,EXPORT,folder
from development import setup_fit,fit,design,apply
from supplement import enrich
from stain import maps
from attention_v034 import report
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

PROTOCOL=json.loads((HERE/'protocol.json').read_text())
MODES=PROTOCOL['methods']


def manifest():
    files=[*HERE.glob('*.py'),HERE/'protocol.json',HERE.parent/'attention_v034/report.py',
           RUN/'CACHE_READY.json',*[path(*spec).with_suffix('.json') for spec in SPECS]]
    return {str(k.relative_to(HERE.parents[1])):env.sha(k) for k in files}


def check_base(scope,s,f,rows,base,test):
    root=folder(scope,s,f)
    csv=root/'outer_predictions_restricted.csv'
    prior=json.loads((root/'outer_receipt.json').read_text())
    assert env.sha(csv)==prior.get('prediction_sha256',prior.get('sha256'))
    ref=pd.read_csv(csv,dtype={'id':str}).set_index('id')
    assert len(ref)==len(test)
    old=ref.loc[rows.case_id.iloc[test].astype(str),'probability'].to_numpy()
    assert np.allclose(base[test],old,atol=1e-7,rtol=1e-7)


def train(spec,lookup):
    rows,base,pair,x,splits=enrich(*spec,lookup)
    train,valid,y,sd=setup_fit(rows,base,pair,splits)
    va=splits[1]
    params={}
    for method in MODES:
        beta=fit(x,method,train,y[pair[train]])
        adjustment=design(x,method,train)@beta
        strength=PROTOCOL['strength']*sd
        p=apply(base,pair,adjustment,strength)
        pos=np.sort(p[va][y[va]==1])[::-1]
        cut=pos[int(np.ceil(.9*len(pos)))-1]
        params[method]=dict(beta=beta.tolist(),strength=float(strength),threshold=float(cut))
    return params


def head_path(spec):
    return RUN/'heads'/('%s_%d_%d.json'%spec)


def predict(spec,lookup):
    scope,s,f=spec
    rows,base,pair,x,splits=enrich(*spec,lookup)
    train,valid,y,sd=setup_fit(rows,base,pair,splits)
    test=splits[2]
    check_base(scope,s,f,rows,base,test)
    params=json.loads(head_path(spec).read_text())
    out={}
    for method,config in params.items():
        delta=design(x,method,train)@np.array(config['beta'])
        p=apply(base,pair,delta,config['strength'])
        absent=np.setdiff1d(test,pair)
        assert np.array_equal(p[absent],base[absent])
        out[method]=pd.DataFrame(dict(id=rows.case_id.iloc[test].astype(str).values,
            group=rows.identity_key.iloc[test].astype(str).values,fold=f,seed=s,label=y[test],
            probability=p[test],threshold=config['threshold']))
    return out


def summarize(frames,scope,n):
    refs=['original','without_cross','resnet18','all_guided'] if scope=='all' else [
        'pair_original','pair_without_cross','pair_mmtc','pair_guided']
    for key in refs:
        frames[key]=report.predictions(key)
    first=MODES[0]
    pairs=[(first,k) for k in list(frames) if k!=first]
    pairs.extend([(m,refs[1]) for m in MODES[1:]])
    if scope=='pair':
        pairs.append(('pair_without_cross','pair_mmtc'))
    res=report.evaluate(frames,pairs,n)
    res['by_seed']={}
    for name,df in frames.items():
        res['by_seed'][name]=[dict(auroc=float(roc_auc_score(d.label,d.probability)),
             auprc=float(average_precision_score(d.label,d.probability))) for s,d in df.groupby('seed')]
    return res


def run():
    torch.set_num_threads(3)
    lookup=maps(env.data()[0])
    lock=RUN/'frozen.json'
    if not lock.exists():
        source=manifest()
        hashes={}
        for spec in SPECS:
            params=train(spec,lookup)
            h=head_path(spec)
            env.save(h,params)
            hashes[h.name]=env.sha(h)
        assert source==manifest()
        env.save(lock,dict(source=source,heads=hashes))
    frozen=json.loads(lock.read_text())
    assert manifest()==frozen['source']
    result={}
    for scope,n in [('all',580),('pair',415)]:
        groups={k:[] for k in MODES}
        for spec in SPECS:
            if spec[0]!=scope:
                continue
            head=head_path(spec)
            assert env.sha(head)==frozen['heads'][head.name]
            for k,df in predict(spec,lookup).items():
                groups[k].append(df)
        frames={k:pd.concat(v).sort_values(['seed','id']).reset_index(drop=True) for k,v in groups.items()}
        for k,df in frames.items():
            df.to_csv(RUN/'restricted'/f'{scope}_{k}.csv',index=False)
        result[scope]=summarize(frames,scope,n)
        if scope=='all':
            ids=set(report.predictions('pair_mmtc').id)
            group={k:d[d.id.isin(ids)].reset_index(drop=True) for k,d in frames.items()}
            result['paired_subset']=report.evaluate(group,[(MODES[0],ref) for ref in
                   ['without_cross','original',MODES[1]]],415)
    env.save(EXPORT/'results.json',result)
    env.save(EXPORT/'COMPLETE.json',dict(heads=len(SPECS)*len(MODES),frozen=env.sha(lock),
            summary=env.sha(EXPORT/'results.json'),protocol=PROTOCOL))
    for key,d in result.items():
        print(key,{k:round(v['AUROC']['mean'],5) for k,v in d['methods'].items()})
        for pair,row in d['contrasts'].items():
            print(pair,row['AUROC'])


if __name__=='__main__':
    os.umask(0o077)
    with (RUN/'locked_run.lock').open('a') as lock:
        env.fcntl.flock(lock,env.fcntl.LOCK_EX|env.fcntl.LOCK_NB)
        run()
