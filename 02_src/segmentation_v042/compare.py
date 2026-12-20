"""Validation comparison only. Use each training fold's validation set for selection."""
from cache_predictions import *
from scoring import stats,summary
import pandas as pd

def options(a,b,c):
    return {'base':(a+b)/2, 'large':(a+c)/2,
            'both':(a+b+c)/3,'balanced':.5*a+.25*(b+c),
            'semantic':(b+c)/2,'tilt':.35*a+.2*b+.45*c}

def choose():
    results=[]
    for fold in range(5):
        val=Split(fold,'val')
        for seed in SEEDS:
            a,b,c=[read('val',key,seed,fold,val) for key in ('full','head','large')]
            comp=options(a,b,c)
            res={k:metric(s>=.5,val.y).mean(0).tolist() for k,s in comp.items()}
            results.append(dict(fold=fold,seed=seed,metrics=res))
    stats={k:np.array([row['metrics'][k] for row in results]) for k in results[0]['metrics']}
    for k,v in stats.items():print(k,v.mean(0),v.std(0),flush=True)
    save(OUT/'validation_summary.json',dict(validation=results,
            mean={k:v.mean(0).tolist() for k,v in stats.items()}))
if __name__=='__main__':
    cache('val')
    choose()
