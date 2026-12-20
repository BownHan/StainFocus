"""EXP-1/4: frozen predictions only; source thresholds chosen without target labels."""
from pathlib import Path
import json
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
R=Path(__file__).resolve().parents[1];O=R/'06_reports/export/word_revision_v031';O.mkdir(exist_ok=True,parents=True);seeds=[2026,2027,2028]
roots={'resnet18':'review_matched_v1/fits/classification/core','proposed':'review_matched_v1/fits/classification/full','heatmap':'deadline_roi_v1/fits/classification/roi_core',**{k:f'deadline_baselines_v2/fits/classification/{k}' for k in ['resnet50','densenet121','kim2022_roi_channel_r50_adapt']}}
ext={};tables={}
for model,root in roots.items():
 if model=='heatmap':continue
 runs=[];perseed={}
 for seed in seeds:
  # Lock a simple arithmetic mean of five validation thresholds, independent of target labels.
  ts=[json.loads((R/f'05_runs/{root}/seed{seed}/fold{f}/train_metrics.json').read_text())['threshold'] for f in range(5)];threshold=float(np.mean(ts))
  df=pd.concat([pd.read_csv(R/f'10_malhari/external/{model}/seed{seed}/fold{f}.csv') for f in range(5)]).groupby('id',as_index=False).agg(label=('label','first'),probability=('probability','mean')).sort_values('id');assert len(df)==32
  y=df.label.to_numpy();p=df.probability.to_numpy();row={'seed':seed,'source_thresholds':ts,'mean_source_threshold':threshold}
  for label,t in [('source',threshold),('default',.5)]:
   z=p>=t;row[label]={'accuracy':float((z==y).mean()),'sensitivity':float(z[y==1].mean()),'specificity':float((~z[y==0]).mean())}
  runs.append(row);perseed[seed]=df
 tables[model]=runs;ext[model]=perseed
contrasts={};rng=np.random.default_rng(20261128)
for baseline in ['resnet18','densenet121']:
 a=ext['proposed'];b=ext[baseline];y=a[2026].label.to_numpy();assert all(a[s].id.equals(b[s].id) for s in seeds)
 def delta(ix):return float(np.mean([roc_auc_score(y[ix],a[s].probability.to_numpy()[ix])-roc_auc_score(y[ix],b[s].probability.to_numpy()[ix]) for s in seeds]))
 values=[]
 while len(values)<5000:
  ix=rng.integers(0,len(y),len(y))
  if len(np.unique(y[ix]))==2:values.append(delta(ix))
 contrasts[baseline]={'delta_AUROC':delta(np.arange(len(y))),'ci95':np.quantile(values,[.025,.975]).tolist(),'bootstrap':5000}
(O/'threshold_transfer.json').write_text(json.dumps({'protocol':'Mean five Private validation thresholds per seed, applied to mean five source-fold probabilities; no target selection. 5000 paired case bootstrap.','models':tables,'paired_AUROC':contrasts},indent=2))
images=pd.read_csv(R/'01_data/manifests/images.csv');phase=images.groupby('case_id').phase.agg(lambda z: {'acetic','iodine'}.issubset(set(z)))
frames={k:pd.concat([pd.read_csv(R/f'05_runs/{roots[k]}/seed{s}/fold{f}/outer_predictions_restricted.csv') for f in range(5) for s in seeds]) for k in ['resnet18','heatmap','proposed']}
output={}
for paired in [True,False]:
 label='paired' if paired else 'missing_phase';rows={}
 for k,df in frames.items():
  df=df[df.id.map(phase)==paired];metric=[]
  for seed in seeds:
   sub=df[df.seed==seed];metric.append([roc_auc_score(sub.label,sub.probability),average_precision_score(sub.label,sub.probability)])
  rows[k]={'n':len(sub),'positive':int(sub.label.sum()),'seed_metrics':metric,'mean':np.mean(metric,axis=0).tolist(),'sd':np.std(metric,axis=0,ddof=1).tolist()}
 rows['full_minus_resnet18']=(np.array(rows['proposed']['mean'])-rows['resnet18']['mean']).tolist();rows['full_minus_heatmap']=(np.array(rows['proposed']['mean'])-rows['heatmap']['mean']).tolist();output[label]=rows
assert output['paired']['proposed']['n']==415 and output['missing_phase']['proposed']['n']==165
(O/'phase_subgroups.json').write_text(json.dumps(output,indent=2));print('EXP-1 and EXP-4 complete; aggregates exported.')
