"""Equal-budget native comparator queue, isolated from historical experiments."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='6'
os.environ['TORCH_CUDNN_V8_API_DISABLED']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import argparse,fcntl,gc,hashlib,json,math,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];SOURCE=Path(__file__).resolve().parent
for name in ['colpo_v2','strong_core_v4','structural_followup_v5','review_matched_v1']:
    sys.path.insert(0,str(ROOT/'02_src'/name))
import numpy as np,pandas as pd,torch
from torch.utils.data import DataLoader
from runtime import data,partition,setup,save,close_loaders
from v5_data import SynchronizedClassRecords,StrongerGeometrySegImages
from v4_data import ClassStructureRecords,SegStructureImages,class_structure_collate
from v4_dual import weighted_probability_bce
import train_v4 as base
from run import EMA,overlap_loss
from review_metrics import counts,scores
# Ensure local models adapter wins over generic installed packages.
import importlib.util
spec=importlib.util.spec_from_file_location('review_independent_models',SOURCE/'models.py');models=importlib.util.module_from_spec(spec);spec.loader.exec_module(models)
P=json.loads((SOURCE/'protocol.json').read_text());RUN=ROOT/'05_runs/deadline_baselines_v2';EXPORT=ROOT/'06_reports/export/deadline_baselines_v2'
torch.use_deterministic_algorithms(True)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def specs():return [(t,n,f,s) for s in P['seeds'] for f in P['folds'] for t in ['classification','segmentation'] for n in P[t]]
def dest(task,name,fold,seed,smoke=False):return RUN/('smoke' if smoke else 'fits')/task/name/f'seed{seed}'/f'fold{fold}'
def verify():
    r=json.loads((RUN/'release.json').read_text())
    for p,h in r['files'].items():
        if not p.endswith('.pt'):assert sha(ROOT/p)==h,p
    return sha(RUN/'release.json')
def release():
    roots=[SOURCE]+[ROOT/'02_src'/n for n in ['colpo_v2','strong_core_v4','structural_followup_v5','review_matched_v1']]
    files={str(p.relative_to(ROOT)):sha(p) for d in roots for p in d.glob('*.py')}
    for p in [SOURCE/'protocol.json',ROOT/'01_data/manifests/cases.csv',ROOT/'01_data/manifests/images.csv']:files[str(p.relative_to(ROOT))]=sha(p)
    for seed in P['seeds']:
        for fold in P['folds']:
            p=ROOT/f'05_runs/review_matched_v1/fits/segmentation/core/seed{seed}/fold{fold}/model.pt'; files[str(p.relative_to(ROOT))]=sha(p)
    value={'files':files,'protocol':P}
    if (RUN/'release.json').exists():assert json.loads((RUN/'release.json').read_text())==value
    else:save(RUN/'release.json',value)

def loaders_for(task,fold):
    images,cases=data();train,val,_=partition(cases,fold)
    if task=='classification':
        loaders=[DataLoader(SynchronizedClassRecords(c,images,i==0),batch_size=4 if i==0 else 8,shuffle=i==0,collate_fn=class_structure_collate,num_workers=2,pin_memory=True,persistent_workers=True) for i,c in enumerate([train,val])]
        weight=math.sqrt((len(train)-train.binary_label.sum())/train.binary_label.sum())
    else:
        loaders=[DataLoader(StrongerGeometrySegImages(images[images.case_id.isin(c.case_id)],i==0),batch_size=8,shuffle=i==0,num_workers=2,pin_memory=True,persistent_workers=True) for i,c in enumerate([train,val])];weight=None
    return loaders,weight

def forward(model,batch,weight=None):
    x=batch[0].cuda();task=model.task;y=batch[2] if task=='classification' else batch[1]
    with torch.autocast('cuda'):
        out=model(x,batch[1].cuda(),len(y)) if task=='classification' else model(x)
    loss=weighted_probability_bce(out,y.cuda(),weight) if task=='classification' and weight is not None else overlap_loss(out,y.cuda()) if task=='segmentation' else None
    return out,loss,y

def evaluate(model,loader,frame=None,cases=None):
    rows=[];model.eval()
    with torch.inference_mode():
        for batch in loader:
            out,_,y=forward(model,batch)
            if model.task=='classification':
                for identifier,label,p in zip(batch[3],y.tolist(),out.float().cpu().tolist()):
                    row={'id':identifier,'label':label,'probability':p}
                    if cases is not None:row['group']=cases.loc[cases.case_id==identifier,'identity_key'].iloc[0]
                    rows.append(row)
            else:
                for mask,gt,index in zip((out.float().sigmoid().cpu().numpy()[:,0]>=.5),y.numpy()[:,0],batch[2].tolist()):
                    row={'id':index,**counts(mask,gt)}
                    if frame is not None:row.update(id=frame.iloc[index].image_id,group=frame.iloc[index].identity_key)
                    rows.append(row)
    values=pd.DataFrame(rows);return scores(values,model.task),values

def fit(task,name,fold,seed,smoke=False):
    if not smoke and (RUN/'outer_gate.json').exists():raise RuntimeError('Training is closed')
    digest=verify();out=dest(task,name,fold,seed,smoke)
    if (out/'train_metrics.json').exists():
        r=json.loads((out/'train_metrics.json').read_text());assert r['checkpoint_sha256']==sha(out/'model.pt') and r['release_sha256']==digest;return r
    setup(seed+100*fold);loaders,weight=loaders_for(task,fold);model=models.Independent(task,name,fold,seed).cuda();opt=model.optimizer()
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:.1+.9*.5*(1+math.cos(math.pi*e/45)));ema=EMA(model);scaler=torch.amp.GradScaler('cuda')
    best=-1.;patience=P['patience'];state=None;history=[];start=time.time()
    try:
        for ep in range(1,(1 if smoke else 45)+1):
            verify();model.train();model.training_statistics();opt.zero_grad(set_to_none=True);losses=[];updates=0;n=len(loaders[0]);accum=4 if task=='classification' else 1
            for i,batch in enumerate(loaders[0]):
                _,loss,_=forward(model,batch,weight)
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
                scaler.scale(loss/min(accum,n-(i//accum)*accum)).backward()
                if (i+1)%accum==0 or i+1==n:
                    step=base.amp_optimizer_step(opt,scaler);ema.update(model,step['successful']);updates+=int(step['successful']);opt.zero_grad(set_to_none=True)
                losses.append(float(loss.detach()))
            with ema.apply(model):
                metrics,_=evaluate(model,loaders[1]);score=metrics['AUROC' if task=='classification' else 'Dice']
                if not np.isfinite(score):raise RuntimeError('Invalid validation score')
                if score>best:best=score;best_epoch=ep;patience=8;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                else:patience-=1
            row={'epoch':ep,'loss':float(np.mean(losses)),'updates':updates,'validation':metrics,'seconds':time.time()-start};history.append(row);scheduler.step();save(out/'progress.json',{'history':history});print(json.dumps({'task':task,'name':name,'fold':fold,'seed':seed,**row}),flush=True)
            if patience==0:break
        assert sum(r['updates'] for r in history)>0
        model.load_state_dict(state);metrics,values=evaluate(model,loaders[1]);assert abs(metrics['AUROC' if task=='classification' else 'Dice']-best)<1e-7
        threshold=None
        if task=='classification':
            positive=np.sort(values.loc[values.label==1,'probability'].values)[::-1];threshold=float(positive[math.ceil(.9*len(positive))-1])
        out.mkdir(parents=True,exist_ok=True);torch.save(state,out/'model.pt')
        report={'task':task,'name':name,'fold':fold,'seed':seed,'validation':metrics,'threshold':threshold,'history':history,'best_epoch':best_epoch,'checkpoint_sha256':sha(out/'model.pt'),'release_sha256':digest,'smoke':smoke};save(out/'train_metrics.json',report);return report
    finally:
        close_loaders(loaders);del model,opt,ema,state;gc.collect();torch.cuda.empty_cache()

def outer():
    images,cases=data()
    for task,name,fold,seed in specs():
        verify();out=dest(task,name,fold,seed);r=json.loads((out/'train_metrics.json').read_text());assert r['checkpoint_sha256']==sha(out/'model.pt');csv=out/'outer_predictions_restricted.csv'
        if csv.exists():assert sha(csv)==json.loads((out/'outer_receipt.json').read_text())['prediction_sha256'];continue
        setup(seed+100*fold);_,_,test=partition(cases,fold);frame=images[images.case_id.isin(test.case_id)].reset_index(drop=True)
        model=models.Independent(task,name,fold,seed).cuda();model.load_state_dict(torch.load(out/'model.pt',map_location='cpu',weights_only=True))
        dataset=ClassStructureRecords(test,images,False) if task=='classification' else SegStructureImages(frame,False)
        loader=DataLoader(dataset,batch_size=8,collate_fn=class_structure_collate if task=='classification' else None,num_workers=2)
        _,values=evaluate(model,loader,frame,cases);assert len(values)==(len(test) if task=='classification' else len(frame)) and not values.id.duplicated().any()
        values['fold']=fold;values['seed']=seed;values['threshold']=r['threshold'];temp=csv.with_suffix('.tmp');values.to_csv(temp,index=False);temp.replace(csv);save(out/'outer_receipt.json',{'prediction_sha256':sha(csv),'checkpoint_sha256':r['checkpoint_sha256'],'training_updates':0})
        del model,loader;gc.collect();torch.cuda.empty_cache()
    summaries=[]
    for task in ['classification','segmentation']:
        for name in P[task]:
            frame=pd.concat([pd.read_csv(dest(task,name,f,s)/'outer_predictions_restricted.csv') for s in P['seeds'] for f in P['folds']],ignore_index=True)
            rows=[scores(frame[frame.seed==s],task) for s in P['seeds']]
            for metric in rows[0]:
                v=[r[metric] for r in rows if r[metric] is not None]
                summaries.append({'task':task,'name':name,'metric':metric,'mean':float(np.mean(v)) if v else None,'sd':float(np.std(v,ddof=1)) if len(v)>1 else None})
    save(EXPORT/'summary.json',{'protocol':P,'metrics':summaries})

def main(smoke):
    release()
    if smoke:
        for task in ['classification','segmentation']:
            for name in P[task]:fit(task,name,0,2026,True)
        save(RUN/'SMOKE_PASSED.json',{'models':sum(len(P[t]) for t in ['classification','segmentation']),'release_sha256':verify()});return
    assert (RUN/'SMOKE_PASSED.json').exists()
    if not (RUN/'outer_gate.json').exists():
        for s in specs():fit(*s)
        save(RUN/'outer_gate.json',{'fits':len(specs()),'release_sha256':verify()})
    outer();save(RUN/'COMPLETE.json',{'summary_sha256':sha(EXPORT/'summary.json'),'fits':len(specs())})

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args();RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:main(args.smoke)
        except Exception as exc:
            save(RUN/'FAILED.json',{'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()});raise
