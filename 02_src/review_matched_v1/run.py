"""Fixed matched fits, then one complete outer pass. Resume by hashed receipts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='6'
os.environ['TORCH_CUDNN_V8_API_DISABLED']='1'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse, gc, hashlib, json, math, sys, time, fcntl, traceback
from contextlib import contextmanager
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
SOURCE=Path(__file__).resolve().parent
for folder in ['colpo_v2','strong_core_v4','structural_followup_v5','structural_followup_v7']:
    sys.path.insert(0,str(ROOT/'02_src'/folder))
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import v7_train
import train_v4 as base
from runtime import setup,data,partition,save,close_loaders
from v4_data import ClassStructureRecords,SegStructureImages,class_structure_collate
from v4_dual import StrongClassifier,StrongSegmenter
from review_metrics import counts,scores
P=json.loads((SOURCE/'protocol.json').read_text())
RUN=ROOT/'05_runs/review_matched_v1'
EXPORT=ROOT/'06_reports/export/review_matched_v1'
torch.use_deterministic_algorithms(True)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def directory(task,variant,fold,seed,smoke=False):return RUN/('smoke' if smoke else 'fits')/task/variant/f'seed{seed}'/f'fold{fold}'
def specs():return [(t,v,f,s) for s in P['seeds'] for f in P['folds'] for t in P['tasks'] for v in P['variants']]

class EMA:
    def __init__(self,model):self.shadow={k:v.detach().clone() for k,v in model.state_dict().items()}
    @torch.no_grad()
    def update(self,model,successful):
        if successful:
            for k,v in model.state_dict().items():
                if v.is_floating_point():self.shadow[k].mul_(.99).add_(v.detach(),alpha=.01)
                else:self.shadow[k].copy_(v)
    @contextmanager
    def apply(self,model):
        raw={k:v.detach().clone() for k,v in model.state_dict().items()};model.load_state_dict(self.shadow)
        try:yield
        finally:model.load_state_dict(raw)

def make(task,variant,fold,seed):
    candidate='C5' if task=='classification' else 'S5'
    model,opt,_,loaders,weight=v7_train.make(candidate,fold,seed)
    if variant=='core':
        ids={id(p) for p in model.core.parameters()}
        opt.param_groups=[g for g in opt.param_groups if all(id(p) in ids for p in g['params'])]
        for param in model.structure.parameters():param.requires_grad_(False)
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:.1+.9*.5*(1+math.cos(math.pi*e/P['epochs'])))
    return model,opt,schedule,loaders,math.sqrt(weight) if weight else None

def overlap_loss(logits,target):
    p=logits.float().sigmoid();axes=(1,2,3);tp=(p*target).sum(axes);ps=p.sum(axes);ys=target.sum(axes)
    dice=(2*tp+1)/(ps+ys+1);iou=(tp+1)/(ps+ys-tp+1)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),target)+.5*(1-dice).mean()+.5*(1-iou).mean()

def forward(model,batch,task,variant,weight=None):
    result,loss,y,x,heat=base.forward_batch(model,batch,task,variant=='full',weight)
    if task=='segmentation':loss=overlap_loss(result['mask_logits'],y.cuda())
    return result,loss,y,x

def evaluate(model,loader,task,variant,frame=None,cases=None,fold=None,seed=None):
    model.eval();rows=[]
    with torch.inference_mode():
        for batch in loader:
            out,_,target,_=forward(model,batch,task,variant)
            if task=='classification':
                probabilities=out['probability'].float().cpu().numpy()
                for identifier,y,p in zip(batch[3],target.tolist(),probabilities):
                    row={'id':identifier,'label':y,'probability':float(p)}
                    if cases is not None:row['group']=cases.loc[cases.case_id==identifier,'identity_key'].iloc[0]
                    rows.append(row)
            else:
                pred=out['mask_logits'].float().sigmoid().cpu().numpy()[:,0]>=.5
                for mask,gt,index in zip(pred,target.numpy()[:,0],batch[2].tolist()):
                    row={'id':index,**counts(mask,gt)}
                    if frame is not None:
                        record=frame.iloc[index];row.update(id=record.image_id,group=record.identity_key)
                    rows.append(row)
    values=pd.DataFrame(rows);values['fold']=fold;values['seed']=seed
    return scores(values,task),values

def epoch(model,opt,scaler,loader,task,variant,weight,ema,max_batches=None):
    model.train();v7_train.freeze_statistics(model,'C5' if task=='classification' else 'S5')
    n=min(len(loader),max_batches) if max_batches else len(loader);accum=4 if task=='classification' else 1
    losses=[];first=None;updates=0;opt.zero_grad(set_to_none=True)
    for i,batch in enumerate(loader):
        if i>=n:break
        _,loss,y,x=forward(model,batch,task,variant,weight)
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
        if first is None:first={'x':base.tensor_sha(x),'y':base.tensor_sha(y)}
        scaler.scale(loss/min(accum,n-(i//accum)*accum)).backward()
        if (i+1)%accum==0 or i+1==n:
            step=base.amp_optimizer_step(opt,scaler);ema.update(model,step['successful']);updates+=int(step['successful']);opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
    return {'loss':float(np.mean(losses)),'first_batch':first,'updates':updates}

def verify_release():
    release=json.loads((RUN/'release.json').read_text())
    for name,digest in release['files'].items():assert sha(ROOT/name)==digest,name
    return sha(RUN/'release.json')

def fit(task,variant,fold,seed,smoke=False):
    if not smoke and (RUN/'outer_gate.json').exists():raise RuntimeError('Training closed after outer gate')
    release=verify_release();out=directory(task,variant,fold,seed,smoke);reportfile=out/'train_metrics.json'
    if reportfile.exists():
        report=json.loads(reportfile.read_text());assert report['checkpoint_sha256']==sha(out/'model.pt');assert report['release_sha256']==release
        return report
    if (out/'model.pt').exists():raise RuntimeError('Orphan checkpoint: review before recovery')
    model,opt,schedule,loaders,weight=make(task,variant,fold,seed)
    initial=base.state_sha(model.core);ema=EMA(model);scaler=torch.amp.GradScaler('cuda')
    history=[];best=-1.;best_epoch=0;patience=P['patience'];state=None;start=time.time()
    try:
        for ep in range(1,(1 if smoke else P['epochs'])+1):
            verify_release();row=epoch(model,opt,scaler,loaders[0],task,variant,weight,ema,None)
            with ema.apply(model):
                metrics,_=evaluate(model,loaders[1],task,variant)
                value=metrics['AUROC' if task=='classification' else 'Dice']
                if not np.isfinite(value):raise RuntimeError('Invalid validation metric')
                if value>best:
                    best=value;best_epoch=ep;patience=P['patience'];state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:patience-=1
            row.update(epoch=ep,validation=metrics,seconds=time.time()-start);history.append(row);schedule.step()
            save(out/'progress.json',{'task':task,'variant':variant,'fold':fold,'seed':seed,'history':history})
            print(json.dumps({'task':task,'variant':variant,'fold':fold,'seed':seed,**row}),flush=True)
            if patience==0:break
        model.load_state_dict(state);metrics,values=evaluate(model,loaders[1],task,variant)
        assert abs(metrics['AUROC' if task=='classification' else 'Dice']-best)<1e-7
        threshold=None
        if task=='classification':
            positive=np.sort(values.loc[values.label==1,'probability'].values)[::-1];threshold=float(positive[math.ceil(.9*len(positive))-1])
        report={'task':task,'variant':variant,'fold':fold,'seed':seed,'history':history,'initial_core_sha256':initial,'first_batch':history[0]['first_batch'],'best_epoch':best_epoch,'validation':metrics,'threshold':threshold,'seconds':time.time()-start,'release_sha256':release,'smoke':smoke}
        out.mkdir(parents=True,exist_ok=True);torch.save(state,out/'model.pt');report['checkpoint_sha256']=sha(out/'model.pt');save(reportfile,report)
        return report
    finally:
        close_loaders(loaders);del model,opt,loaders,state,ema;gc.collect();torch.cuda.empty_cache()

def audit(smoke=False):
    checks=[]
    for task in P['tasks']:
        for fold in ([0] if smoke else P['folds']):
            for seed in ([2026] if smoke else P['seeds']):
                pair=[json.loads((directory(task,v,fold,seed,smoke)/'train_metrics.json').read_text()) for v in P['variants']]
                assert pair[0]['initial_core_sha256']==pair[1]['initial_core_sha256']
                assert pair[0]['first_batch']==pair[1]['first_batch']
                assert all(sum(row['updates'] for row in p['history'])>0 for p in pair), 'No successful optimizer update'
                checks.append({'task':task,'fold':fold,'seed':seed,'matched_initialization_and_batch':True})
    save(RUN/('SMOKE_PASSED.json' if smoke else 'MATCHING_AUDIT.json'),{'checks':checks,'release_sha256':verify_release()})

def outer():
    verify_release();images,cases=data();allrows={}
    for task,variant,fold,seed in specs():
        out=directory(task,variant,fold,seed);report=json.loads((out/'train_metrics.json').read_text());csv=out/'outer_predictions_restricted.csv'
        assert sha(out/'model.pt')==report['checkpoint_sha256']
        if csv.exists():
            receipt=json.loads((out/'outer_receipt.json').read_text());assert receipt['prediction_sha256']==sha(csv)
            continue
        setup(seed+100*fold);_,_,test=partition(cases,fold);frame=images[images.case_id.isin(test.case_id)].reset_index(drop=True)
        model=(StrongClassifier() if task=='classification' else StrongSegmenter()).cuda().eval()
        model.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True))
        dataset=ClassStructureRecords(test,images,False) if task=='classification' else SegStructureImages(frame,False)
        loader=DataLoader(dataset,batch_size=8,collate_fn=class_structure_collate if task=='classification' else None,num_workers=2)
        _,values=evaluate(model,loader,task,variant,frame=frame,cases=cases,fold=fold,seed=seed)
        assert len(values)==(len(test) if task=='classification' else len(frame)) and not values.id.duplicated().any()
        values['threshold']=report['threshold'];temp=csv.with_suffix('.tmp');values.to_csv(temp,index=False);temp.replace(csv)
        save(out/'outer_receipt.json',{'prediction_sha256':sha(csv),'checkpoint_sha256':report['checkpoint_sha256'],'training_updates':0})
        del model,loader;gc.collect();torch.cuda.empty_cache()
    export()

def export():
    summaries=[];contrasts=[];rng=np.random.default_rng(20261126)
    for task in P['tasks']:
        frames={v:pd.concat([pd.read_csv(directory(task,v,f,s)/'outer_predictions_restricted.csv') for s in P['seeds'] for f in P['folds']],ignore_index=True) for v in P['variants']}
        for variant,frame in frames.items():
            seed_metrics=[scores(frame[frame.seed==s],task) for s in P['seeds']]
            for metric in seed_metrics[0]:
                vals=[x[metric] for x in seed_metrics if x[metric] is not None]
                summaries.append({'task':task,'variant':variant,'metric':metric,'mean':float(np.mean(vals)) if vals else None,'sd':float(np.std(vals,ddof=1)) if len(vals)>1 else None})
        paired=frames['core'].merge(frames['full'],on=['id','seed','fold','group'],suffixes=('_core','_full'),validate='one_to_one')
        groups=paired.group.unique();bygroup={g:np.where(paired.group.values==g)[0] for g in groups}
        metrics=['AUROC','AUPRC'] if task=='classification' else ['dice','iou']
        def deltas(sample):
            out={m:[] for m in metrics}
            for seed in P['seeds']:
                s=sample[sample.seed==seed]
                for m in metrics:
                    if task=='classification':
                        if s.label_core.nunique()<2:continue
                        from sklearn.metrics import roc_auc_score,average_precision_score
                        fn=roc_auc_score if m=='AUROC' else average_precision_score
                        value=fn(s.label_core,s.probability_full)-fn(s.label_core,s.probability_core)
                    else:value=float((s[m+'_full']-s[m+'_core']).mean())
                    out[m].append(value)
            return {m:float(np.mean(v)) for m,v in out.items()}
        observed=deltas(paired);boot={m:[] for m in metrics}
        for _ in range(5000):
            indices=np.concatenate([bygroup[g] for g in rng.choice(groups,len(groups),replace=True)])
            d=deltas(paired.iloc[indices])
            for m in metrics:boot[m].append(d[m])
        for m in metrics:contrasts.append({'task':task,'metric':m,'full_minus_core':observed[m],'ci95':np.quantile(boot[m],[.025,.975]).tolist(),'bootstrap_groups':len(groups),'bootstrap_replicates':5000})
    save(EXPORT/'summary.json',{'protocol':P,'metrics':summaries,'paired_contrasts':contrasts,'limitations':P['limits']})

def release():
    roots=[SOURCE]+[ROOT/'02_src'/x for x in ['colpo_v2','strong_core_v4','structural_followup_v5','structural_followup_v7']]
    files={str(p.relative_to(ROOT)):sha(p) for d in roots for p in d.glob('*.py')}
    files[str((SOURCE/'protocol.json').relative_to(ROOT))]=sha(SOURCE/'protocol.json')
    files['01_data/manifests/cases.csv']=sha(ROOT/'01_data/manifests/cases.csv')
    files['01_data/manifests/images.csv']=sha(ROOT/'01_data/manifests/images.csv')
    new={'files':files,'protocol':P}
    if (RUN/'release.json').exists():assert json.loads((RUN/'release.json').read_text())==new
    else:save(RUN/'release.json',new)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args();release()
    if args.smoke:
        for task in P['tasks']:
            for variant in P['variants']:fit(task,variant,0,2026,True)
        audit(True)
    else:
        assert (RUN/'SMOKE_PASSED.json').exists()
        if not (RUN/'outer_gate.json').exists():
            for spec in specs():fit(*spec)
            audit();save(RUN/'outer_gate.json',{'release_sha256':verify_release(),'fits':60,'training_closed':True})
        outer();save(RUN/'COMPLETE.json',{'summary_sha256':sha(EXPORT/'summary.json'),'fits':60})


if __name__=='__main__':
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        save(RUN/'process.json',{'pid':os.getpid(),'stage':'smoke' if '--smoke' in sys.argv else 'full','started_unix':time.time()})
        try:main()
        except Exception as exc:
            save(RUN/'FAILED.json',{'pid':os.getpid(),'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),'failed_unix':time.time()})
            raise
