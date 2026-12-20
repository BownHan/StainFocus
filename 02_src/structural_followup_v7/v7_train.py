"""Fixed v7 candidate training. No test fold forward, no architecture changes."""
import v7_env
import argparse,gc,json,math,time
import numpy as np
import torch
from torch.utils.data import DataLoader
import train_v4 as base
from runtime import data,partition,setup,save,close_loaders
from fit_lock import training_lock
from v4_data import class_structure_collate
from train_segmentation import segmentation_loss
from v5_data import SynchronizedClassRecords,StrongerGeometrySegImages
from v7_env import ROOT,RUNS,CONFIG,LOGS,sha,check_release


def task_for(candidate):
 if candidate in ['C5','C6']:return 'classification'
 if candidate in ['S5','S6']:return 'segmentation'
 raise ValueError('Unregistered candidate')


def make(candidate,fold,seed):
 task=task_for(candidate);model,opt,scheduler,loaders,weight=base.make(task,'full',fold,seed)
 close_loaders(loaders);images,cases=data();train,val,_=partition(cases,fold)
 if task=='classification':loaders=[DataLoader(SynchronizedClassRecords(c,images,i==0),batch_size=4 if i==0 else 8,shuffle=i==0,collate_fn=class_structure_collate,num_workers=2,pin_memory=True,persistent_workers=True) for i,c in enumerate([train,val])]
 else:loaders=[DataLoader(StrongerGeometrySegImages(images[images.case_id.isin(c.case_id)],i==0),batch_size=8,shuffle=i==0,num_workers=2,pin_memory=True,persistent_workers=True) for i,c in enumerate([train,val])]
 if candidate in ['C5','S5']:
  for group in opt.param_groups:group['weight_decay']=.01 if candidate in ['C5','C6'] else .001
 if candidate=='S6':
  encoder_ids={id(p) for name,p in model.core.named_parameters() if name.startswith(('stem','layer'))}
  for group in opt.param_groups:
   ids={id(p) for p in group['params']}
   if ids & encoder_ids:
    assert ids<=encoder_ids;group['lr']=3e-6

 return model,opt,scheduler,loaders,weight


def freeze_statistics(model,candidate):
 roots=([model.core,model.structure.local] if candidate in ['C5','C6'] else [model.core.stem,model.core.layer1,model.core.layer2,model.core.layer3,model.core.layer4] if candidate in ['S5','S6'] else [])
 for root in roots:
  for module in root.modules():
   if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):module.eval()


def ranking_loss(probability,target):
 p=probability.float().clamp(1e-6,1-1e-6);z=torch.logit(p);positive=z[target>0.5];negative=z[target<=0.5]
 if not len(positive) or not len(negative):return z.sum()*0.
 return torch.nn.functional.softplus(-(positive[:,None]-negative[None,:])).mean()


def candidate_loss(candidate,result,original_loss,target,weight=None,heat=None):
 if candidate=='C6':return original_loss+.1*ranking_loss(result['probability'],target)
 return original_loss


def train_epoch(model,opt,scaler,loader,candidate,weight,max_batches=None):
 task=task_for(candidate);model.train();freeze_statistics(model,candidate);opt.zero_grad(set_to_none=True);losses=[];aux=[];attempts=success=skips=0;pair_batches=0;first=None
 n=min(len(loader),max_batches) if max_batches is not None else len(loader)
 for step,batch in enumerate(loader):
  if step>=n:break
  result,original,target,x,heat=base.forward_batch(model,batch,task,True,weight)
  loss=candidate_loss(candidate,result,original,target.cuda(),weight,heat)
  if task=='classification':pair_batches+=int(bool((target>.5).any()) and bool((target<=.5).any()))
  if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
  if first is None:first={'images':base.tensor_sha(x),'target':base.tensor_sha(target)}
  accumulation=4 if task=='classification' else 1;divisor=min(accumulation,n-(step//accumulation)*accumulation)
  scaler.scale(loss/divisor).backward()
  if (step+1)%accumulation==0 or step+1==n:
   outcome=base.amp_optimizer_step(opt,scaler);attempts+=1;success+=int(outcome['successful']);skips+=int(outcome['skipped']);opt.zero_grad(set_to_none=True)
  losses.append(float(loss.detach()));aux.append(float((loss-original).detach()))
 if any(not torch.isfinite(x).all() for x in model.state_dict().values()):raise RuntimeError('Nonfinite state')
 return {'loss':float(np.mean(losses)),'additional_objective':float(np.mean(aux)),'microbatches':len(losses),'pair_microbatches':pair_batches,'pair_microbatch_fraction':pair_batches/len(losses) if task=='classification' else None,'optimizer_step_attempts':attempts,'optimizer_steps':success,'amp_skipped_steps':skips,'amp_scale':scaler.get_scale(),'first_batch_sha256':first}


def fit(candidate,fold,seed):
 release=check_release();task=task_for(candidate);out=RUNS/f'{candidate}/seed{seed}/fold{fold}'
 with training_lock(out):
  if (out/'train_metrics.json').exists():return
  if (out/'model.pt').exists():raise RuntimeError('Orphan checkpoint')
  model,opt,scheduler,loaders,weight=make(candidate,fold,seed);initial=base.state_sha(model.core);scaler=torch.amp.GradScaler('cuda')
  best=-1.;best_epoch=0;patience=6;history=[];state=None;start=time.time()
  for epoch in range(1,31):
   check_release();row=train_epoch(model,opt,scaler,loaders[0],candidate,weight)
   score,metrics,_=base.evaluate(model,loaders[1],task,True)
   if not np.isfinite(score):raise RuntimeError('Nonfinite validation')
   expected=math.ceil(len(loaders[0])/4) if task=='classification' else len(loaders[0]);assert row['optimizer_step_attempts']==expected
   row.update(epoch=epoch,validation=metrics,seconds=time.time()-start);history.append(row)
   print(json.dumps({'candidate':candidate,'task':task,'fold':fold,'seed':seed,**row}),flush=True)
   if score>best:best=score;best_epoch=epoch;patience=6;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
   else:patience-=1
   if scheduler is not None:scheduler.step()
   save(out/'progress.json',{'stage':'train_validation_only','history':history,'best_epoch':best_epoch})
   if patience==0:break
  model.load_state_dict(state);final_score,metrics,arrays=base.evaluate(model,loaders[1],task,True);threshold=None
  if task=='classification':
   y,p=arrays;positive=np.sort(p[y==1])[::-1];threshold=float(positive[int(np.ceil(.9*len(positive)))-1])
  report={'stage':'frozen','candidate':candidate,'task':task,'fold':fold,'seed':seed,'best_epoch':best_epoch,'epochs':len(history),'best_history_score':best,'reloaded_checkpoint_validation':metrics,'threshold':threshold,'history':history,'initial_core_sha256':initial,'release_sha256':release,'protocol_sha256':sha(CONFIG/'protocol.json'),'seconds':time.time()-start,'outer_evaluated':False,'total_optimizer_step_attempts':sum(r['optimizer_step_attempts'] for r in history),'total_optimizer_steps':sum(r['optimizer_steps'] for r in history),'total_amp_skipped_steps':sum(r['amp_skipped_steps'] for r in history)}
  torch.save({'model':state,'report':report},out/'model.pt');report['checkpoint_sha256']=sha(out/'model.pt');save(out/'train_metrics.json',report)
  close_loaders(loaders);del model,opt,loaders,state;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate',choices=['C5','C6','S5','S6'],required=True);p.add_argument('--fold',type=int,choices=range(5),required=True);p.add_argument('--seed',type=int,choices=[2026,2027,2028],required=True);a=p.parse_args();fit(a.candidate,a.fold,a.seed)
