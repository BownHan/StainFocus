"""Run target CV and frozen-source external evaluation as distinct experiments."""
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='2'
import sys,importlib.util,json,math,gc,argparse
from pathlib import Path
from mcommon import ROOT,WORK,SOURCE,P,save,sha,freeze,source_checkpoint
spec=importlib.util.spec_from_file_location('malhari_baseline_engine',ROOT/'02_src/deadline_baselines_v2/run_baselines.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
import torch,pandas as pd,numpy as np
from functools import partial
# Small target folds have only one optimizer step per epoch. Avoid losing it
# to the default 65536-scale warm-up overflow. Apply identically to all models.
_original_grad_scaler = torch.amp.GradScaler
torch.amp.GradScaler = partial(_original_grad_scaler, init_scale=1024.0)
from torch.utils.data import DataLoader
from dataset import Cases,collate
from malhari_metrics import describe
from v4_dual import StrongClassifier

def data():return pd.read_csv(WORK/'images.csv'),pd.read_csv(WORK/'cases.csv')
def split(k):
 _,c=data();return c[~c.fold.isin([k,(k+1)%5])],c[c.fold==(k+1)%5],c[c.fold==k]
def loader(c,train=False):
 im,_=data();return DataLoader(Cases(c,im,train),batch_size=4 if train else 2,shuffle=train,collate_fn=collate,num_workers=0)
def loaders_for(task,fold):
 train,val,_=split(fold);return [loader(train,True),loader(val)],math.sqrt((len(train)-train.binary_label.sum())/train.binary_label.sum())
def configure():
 e.RUN=WORK/'cv';e.EXPORT=WORK/'cv_export';e.P={**P,'classification':P['train_models'],'segmentation':[]}
 e.loaders_for=loaders_for;e.verify=freeze;e.release=freeze

def cv(smoke=False):
 configure();digest=freeze()
 if smoke:
  for n in P['train_models']:e.fit('classification',n,0,2026,True)
  save(WORK/'CV_SMOKE_PASSED.json',{'release_sha256':digest,'models':P['train_models']});return
 assert json.loads((WORK/'CV_SMOKE_PASSED.json').read_text())['release_sha256']==digest
 for seed in P['seeds']:
  for fold in P['folds']:
   for n in P['train_models']:
    save(WORK/'STATUS.json',{'stage':'case_level_five_fold_training','model':n,'seed':seed,'fold':fold})
    if not (WORK/'cv/outer_gate.json').exists():e.fit('classification',n,fold,seed)
 save(WORK/'cv/outer_gate.json',{'fits':45,'release_sha256':digest})
 summaries={};_,cases=data()
 for n in P['train_models']:
  frames=[]
  for seed in P['seeds']:
   for fold in P['folds']:
    out=e.dest('classification',n,fold,seed);receipt=json.loads((out/'train_metrics.json').read_text());assert sha(out/'model.pt')==receipt['checkpoint_sha256']
    model=e.models.Independent('classification',n,fold,seed).cuda();model.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True))
    _,_,test=split(fold);_,pred=e.evaluate(model,loader(test),cases=cases);pred['seed']=seed;pred['fold']=fold
    pred.to_csv(out/'outer_predictions_restricted.csv',index=False);frames.append(pred);del model;gc.collect();torch.cuda.empty_cache()
  frame=pd.concat(frames);frame.to_csv(WORK/'cv_export'/f'{n}_predictions_restricted.csv',index=False)
  summaries[n]=describe(frame)
 save(WORK/'cv_summary.json',{'experiment':'Within-Malhari case-level five-fold training; not external validation','models':summaries,'release_sha256':digest})
 save(WORK/'CV_COMPLETE.json',{'fits':45,'summary_sha256':sha(WORK/'cv_summary.json')})

def external(smoke=False):
 digest=freeze();e.setup(2026);_,cases=data();frames=[];receipts={};summaries={}
 if not smoke:assert json.loads((WORK/'EXTERNAL_SMOKE_PASSED.json').read_text())['release_sha256']==digest
 for n in P['external_models']:
  by_seed=[]
  for seed in P['seeds']:
   fold_preds=[]
   for fold in P['folds']:
    path=source_checkpoint(n,fold,seed);receipt=json.loads((path.parent/'train_metrics.json').read_text());assert sha(path)==receipt['checkpoint_sha256'];receipts[str(path)]=receipt['checkpoint_sha256']
    dest=WORK/'external'/n/f'seed{seed}'/f'fold{fold}.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists() and not smoke:
     meta=json.loads(dest.with_suffix('.json').read_text());assert meta=={'checkpoint_sha256':receipt['checkpoint_sha256'],'release_sha256':digest}
     d=pd.read_csv(dest)
    else:
     model=StrongClassifier() if n in ['proposed','resnet18'] else e.models.Independent('classification',n,fold,seed)
     model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True));model.cuda().eval();rows=[]
     with torch.inference_mode():
      for batch in loader(cases.iloc[:1] if smoke else cases):
       x,idx,y,ids,high=batch
       with torch.autocast('cuda'):
        if n in ['proposed','resnet18']:
         # Zero is the implementation's unpaired fallback, not a native-phase annotation.
         out=model(x.cuda(),idx.cuda(),len(y),enabled=n=='proposed',highres=high.cuda(),phases=torch.zeros(len(x),device='cuda',dtype=torch.long))['probability']
        else:out=model(x.cuda(),idx.cuda(),len(y))
       assert torch.isfinite(out).all()
       rows.extend({'id':i,'label':int(a),'probability':float(p),'seed':seed} for i,a,p in zip(ids,y,out.float().cpu()))
     d=pd.DataFrame(rows)
     if not smoke:d.to_csv(dest,index=False);save(dest.with_suffix('.json'),{'checkpoint_sha256':receipt['checkpoint_sha256'],'release_sha256':digest})
     del model;gc.collect();torch.cuda.empty_cache()
    fold_preds.append(d)
    if smoke:break
   if smoke:break
   mean=pd.concat(fold_preds).groupby(['id','label','seed'],as_index=False).probability.mean();by_seed.append(mean)
  if not smoke:
   all_preds=pd.concat(by_seed);summaries[n]=describe(all_preds)
  save(WORK/'STATUS.json',{'stage':'external_frozen_model_evaluation','model':n,'smoke':smoke})
 if smoke:save(WORK/'EXTERNAL_SMOKE_PASSED.json',{'models':P['external_models'],'release_sha256':digest});return
 save(WORK/'source_checkpoint_hashes.json',receipts)
 save(WORK/'external_summary.json',{'experiment':'Frozen Private classifiers on Malhari; five source-fold models averaged per seed; no target training or selection','unknown_phase':P['unknown_phase_policy'],'models':summaries,'release_sha256':digest})
 save(WORK/'EXTERNAL_COMPLETE.json',{'models':5,'source_checkpoints':75,'summary_sha256':sha(WORK/'external_summary.json')})
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('stage',choices=['cv','external']);a.add_argument('--smoke',action='store_true');args=a.parse_args()
 (WORK/'cv_export').mkdir(parents=True,exist_ok=True)
 (cv if args.stage=='cv' else external)(args.smoke)
