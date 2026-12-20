import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score,average_precision_score
from mcommon import P

def describe(frame):
 seeds=sorted(frame.seed.unique());ds=[frame[frame.seed==s].sort_values('id') for s in seeds]
 assert all(d.id.tolist()==ds[0].id.tolist() for d in ds)
 y=ds[0].label.to_numpy();p=np.array([d.probability.to_numpy() for d in ds])
 def calc(y,p):return [roc_auc_score(y,p),average_precision_score(y,p)]
 point=np.array([calc(y,v) for v in p]);rng=np.random.default_rng(20261127);boots=[]
 for _ in range(P['bootstrap']):
  idx=rng.integers(len(y),size=len(y))
  if len(np.unique(y[idx]))<2:continue
  boots.append(np.mean([calc(y[idx],v[idx]) for v in p],axis=0))
 ci=np.quantile(boots,[.025,.975],axis=0)
 return {'n_cases':len(y),'n_positive':int(y.sum()),'seed_metrics':point.tolist(),
 'metrics':{k:{'mean':float(point[:,i].mean()),'sd':float(point[:,i].std(ddof=1)) if len(seeds)>1 else None,'CI95':ci[:,i].tolist()} for i,k in enumerate(['AUROC','AUPRC'])},
 'bootstrap':'5000 case resamples; same cases across seeds; conditional on fitted models',
 'sensitivity_at_0.5':float(np.mean([(v[y==1]>=.5).mean() for v in p])),
 'specificity_at_0.5':float(np.mean([(v[y==0]<.5).mean() for v in p]))}
