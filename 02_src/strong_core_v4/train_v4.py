"""One fixed config/task/fold/seed per process; never performs an outer forward."""
import v4_env
import argparse
import gc
import hashlib
import json
import math
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score
from torch.utils.data import DataLoader

from classifiers import optimizer as native_class_optimizer
from data import Records,SegImages,record_collate
from fit_lock import training_lock
from runtime import close_loaders,data,partition,save,setup
from train_segmentation import segmentation_loss
from v4_contract import core_optimizer
from v4_data import ClassStructureRecords,SegStructureImages,class_structure_collate
from v4_dual import StrongClassifier,StrongSegmenter,weighted_probability_bce
from v4_env import CONFIG,LOGS,ROOT,RUNS,check_release,sha


def tensor_sha(tensor):
    x=tensor.detach().cpu().contiguous()
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def state_sha(module):
    digest=hashlib.sha256()
    for name,value in module.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def make(task,config,fold,seed):
    setup(seed+100*fold)
    images,cases=data();train,val,_=partition(cases,fold)
    full=config=='full'
    if task=='classification':
        cls=ClassStructureRecords if full else Records
        collator=class_structure_collate if full else record_collate
        loaders=[DataLoader(cls(c,images,i==0),batch_size=4 if i==0 else 8,shuffle=i==0,
                            collate_fn=collator,num_workers=2,pin_memory=True,persistent_workers=True)
                 for i,c in enumerate([train,val])]
        model=StrongClassifier().cuda()
        opt=native_class_optimizer(model.core,'resnet18')
        if full:
            local=list(model.structure.local.parameters());ids={id(p) for p in local}
            opt.add_param_group({'params':local,'lr':3e-5})
            opt.add_param_group({'params':[p for p in model.structure.parameters() if id(p) not in ids],'lr':3e-4})
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:.1+.9*.5*(1+math.cos(math.pi*e/30)))
        weight=float((len(train)-train.binary_label.sum())/train.binary_label.sum())
    else:
        cls=SegStructureImages if full else SegImages
        frames=[images[images.case_id.isin(c.case_id)] for c in [train,val]]
        loaders=[DataLoader(cls(frame,i==0),batch_size=8,shuffle=i==0,num_workers=2,pin_memory=True,persistent_workers=True)
                 for i,frame in enumerate(frames)]
        model=StrongSegmenter().cuda();opt=core_optimizer(model.core)
        if full:opt.add_param_group({'params':model.structure.parameters(),'lr':3e-4})
        scheduler=None;weight=None
    return model,opt,scheduler,loaders,weight


def forward_batch(model,batch,task,full,weight=None):
    if task=='classification':
        x,index,y,_=batch[:4]
        extra={'highres':batch[4].cuda(non_blocking=True),'phases':batch[6].cuda(non_blocking=True)} if full else {}
        with torch.autocast('cuda'):
            result=model(x.cuda(non_blocking=True),index.cuda(non_blocking=True),len(y),enabled=full,**extra)
        loss=weighted_probability_bce(result['probability'],y.cuda(),weight) if weight is not None else None
        heat_loss=None
        if full and weight is not None:
            target=torch.nn.functional.interpolate(batch[5].cuda(),result['heat_logits'].shape[-2:],mode='area')
            heat_loss=torch.nn.functional.binary_cross_entropy_with_logits(result['heat_logits'].float(),target)
            loss=loss+.1*heat_loss
        return result,loss,y,x,heat_loss
    x,target,_=batch[:3]
    extra={'companion_images':batch[3].cuda(non_blocking=True),'has_companion':batch[4].cuda(non_blocking=True)} if full else {}
    with torch.autocast('cuda'):
        result=model(x.cuda(non_blocking=True),enabled=full,**extra)
    loss=segmentation_loss(result['mask_logits'],target.cuda())
    return result,loss,target,x,None


def evaluate(model,loader,task,full):
    model.eval();labels=[];probabilities=[];dices=[]
    with torch.inference_mode():
        for batch in loader:
            result,_,target,_,_=forward_batch(model,batch,task,full)
            if task=='classification':
                labels.extend(target.tolist());probabilities.extend(result['probability'].float().cpu().tolist())
            else:
                pred=result['mask_logits'].float().sigmoid().cpu()>=.5;gt=target>0
                intersection=(pred&gt).sum((1,2,3)).float();total=pred.sum((1,2,3))+gt.sum((1,2,3))
                dices.extend(torch.where(total>0,2*intersection/total,1.).tolist())
    if task=='classification':
        y=np.asarray(labels);p=np.asarray(probabilities)
        return float(roc_auc_score(y,p)),{'AUROC':float(roc_auc_score(y,p)),'AUPRC':float(average_precision_score(y,p))},(y,p)
    value=float(np.mean(dices));return value,{'Dice':value},None


def amp_optimizer_step(opt,scaler):
    scale_before=scaler.get_scale()
    scaler.unscale_(opt)
    params=[p for group in opt.param_groups for p in group['params']]
    norm=torch.nn.utils.clip_grad_norm_(params,5.)
    # Original GradScaler semantics: unscale records inf/nan, step skips that
    # optimizer update and update reduces scale. Never count a call as success.
    scaler.step(opt);scaler.update()
    skipped=scaler.get_scale()<scale_before
    if not torch.isfinite(norm) and not skipped:
        raise RuntimeError('Nonfinite gradient norm without a scaler skip')
    return {'successful':not skipped,'skipped':skipped,'scale_before':scale_before,'scale_after':scaler.get_scale()}


def train_epoch(model,opt,scaler,loader,task,full,weight,*,max_batches=None):
    model.train();opt.zero_grad(set_to_none=True);losses=[];heat_losses=[];steps=0;attempts=0;skips=0;first=None
    scale_before_epoch=scaler.get_scale()
    n_batches=min(len(loader),max_batches) if max_batches is not None else len(loader)
    for step,batch in enumerate(loader):
        if step>=n_batches:break
        result,loss,target,x,heat=forward_batch(model,batch,task,full,weight)
        if first is None:first={'images':tensor_sha(x),'target':tensor_sha(target)}
        if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss; no automatic candidate change')
        accumulation=4 if task=='classification' else 1
        divisor=min(accumulation,n_batches-(step//accumulation)*accumulation)
        scaler.scale(loss/divisor).backward()
        if (step+1)%accumulation==0 or step+1==n_batches:
            outcome=amp_optimizer_step(opt,scaler)
            attempts+=1;steps+=int(outcome['successful']);skips+=int(outcome['skipped'])
            opt.zero_grad(set_to_none=True)
        losses.append(float(loss.detach()))
        if heat is not None:heat_losses.append(float(heat.detach()))
    if any(not torch.isfinite(p).all() for p in model.state_dict().values()):raise RuntimeError('Nonfinite model state')
    return {'loss':float(np.mean(losses)),'heatmap_BCE':float(np.mean(heat_losses)) if heat_losses else None,
            'optimizer_steps':steps,'optimizer_step_attempts':attempts,'amp_skipped_steps':skips,
            'amp_scale_before_epoch':scale_before_epoch,'amp_scale_after_epoch':scaler.get_scale(),
            'microbatches':len(losses),'first_batch_sha256':first}


def fit(task,config,fold,seed):
    release_sha=check_release()
    out=RUNS/f'{config}/{task}/seed{seed}/fold{fold}'
    with training_lock(out):
        if (out/'train_metrics.json').exists():
            print('SKIP_COMPLETE',config,task,fold,seed,flush=True);return
        if (out/'model.pt').exists():raise RuntimeError('Orphan checkpoint requires explicit engineering audit')
        model,opt,scheduler,loaders,weight=make(task,config,fold,seed)
        init_sha=state_sha(model.core)
        initial_residual=all(not p.detach().count_nonzero() for p in model.structure.residual.parameters())
        assert initial_residual
        assert len({id(p) for group in opt.param_groups for p in group['params']})==sum(len(group['params']) for group in opt.param_groups)
        scaler=torch.amp.GradScaler('cuda')
        history=[];best=-1.;patience=6;start=time.time();steps=0;attempts=0;skips=0;state=None
        for epoch in range(1,31):
            check_release()
            row=train_epoch(model,opt,scaler,loaders[0],task,config=='full',weight)
            score,metrics,_=evaluate(model,loaders[1],task,config=='full')
            assert np.isfinite(score)
            expected_steps=math.ceil(len(loaders[0])/4) if task=='classification' else len(loaders[0])
            assert row['optimizer_step_attempts']==expected_steps
            steps+=row['optimizer_steps'];attempts+=row['optimizer_step_attempts'];skips+=row['amp_skipped_steps']
            row.update(epoch=epoch,validation=metrics,seconds=time.time()-start)
            history.append(row)
            print(json.dumps({'config':config,'task':task,'fold':fold,'seed':seed,**row}),flush=True)
            if score>best:
                best=score;best_epoch=epoch;patience=6
                state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:patience-=1
            if scheduler is not None:scheduler.step()
            save(out/'progress.json',{'stage':'train_validation_only','history':history,'best_epoch':best_epoch})
            if patience==0:break
        model.load_state_dict(state)
        final_score,final_metrics,arrays=evaluate(model,loaders[1],task,config=='full')
        threshold=None
        if task=='classification':
            y,p=arrays;positive=np.sort(p[y==1])[::-1]
            threshold=float(positive[int(np.ceil(.9*len(positive)))-1])
        report={'stage':'frozen','task':task,'config':config,'fold':fold,'seed':seed,
                'best_epoch':best_epoch,'selection_metric':'AUROC' if task=='classification' else 'Dice',
                'best_history_score':best,'reloaded_checkpoint_validation':final_metrics,
                'history_reload_metric_difference':final_score-best,
                'initial_core_sha256':init_sha,'initial_residual_exactly_zero':bool(initial_residual),
                'history':history,'total_optimizer_steps':steps,'total_optimizer_step_attempts':attempts,
                'total_amp_skipped_steps':skips,'epochs':len(history),
                'threshold':threshold,'parameters':sum(p.numel() for p in model.parameters()),
                'active_parameters':sum(p.numel() for group in opt.param_groups for p in group['params']),
                'seconds':time.time()-start,'release_sha256':release_sha,'protocol_sha256':sha(CONFIG/'protocol.json'),
                'outer_evaluated':False,'task_parameter_independence':'separate process, parameters, optimizer, scaler, clip and checkpoint'}
        torch.save({'model':state,'report':report},out/'model.pt')
        report['checkpoint_sha256']=sha(out/'model.pt')
        save(out/'train_metrics.json',report)
        close_loaders(loaders);del model,opt,loaders,state;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['classification','segmentation'],required=True)
    p.add_argument('--config',choices=['control','full'],required=True);p.add_argument('--fold',type=int,choices=range(5),required=True)
    p.add_argument('--seed',type=int,choices=[2026,2027,2028],required=True)
    a=p.parse_args();fit(a.task,a.config,a.fold,a.seed)
