"""Check normalized stain contrast on the validation split only."""
from development import load,setup_fit,fit,design,apply,scores,STRENGTHS
from extract import torch,env,SPECS,path,EXPORT
from stain import maps,features,uniform_extent
import numpy as np
import os


def enrich(scope,s,f,lookup):
    rows,base,pair,feats,splits=load(scope,s,f)
    p=torch.load(path(scope,s,f),weights_only=True,map_location='cpu')['pairs']
    feats['color']=features(p,lookup)
    feats['equal_extent']=uniform_extent(p,feats['extent'])
    return rows,base,pair,feats,splits


if __name__=='__main__':
    os.umask(0o077)
    torch.set_num_threads(3)
    lookup=maps(env.data()[0])
    for scope in ('all','pair'):
        folds=[]
        for tag,s,f in SPECS:
            if scope!=tag:
                continue
            rows,base,pair,feats,splits=enrich(tag,s,f,lookup)
            train,valid,y,sd=setup_fit(rows,base,pair,splits)
            result={'base':scores(y[valid],base[valid])}
            for mode in ('equal','color','joint_color','equal_color'):
                beta=fit(feats,mode,train,y[pair[train]])
                for strength in STRENGTHS:
                    p=apply(base,pair,design(feats,mode,train)@beta,sd*strength)
                    result[mode+'_'+str(strength)]=scores(y[valid],p[valid])
            folds.append(result)
        summary={k:np.mean([v[k] for v in folds],axis=0).tolist() for k in folds[0]}
        print(scope,summary,flush=True)
        env.save(EXPORT/(scope+'_stain_validation.json'),dict(validation_only=True,mean=summary,folds=folds))
