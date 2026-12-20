"""Document EXP-3: fixed-protocol single-component ablations, isolated outputs."""
import sys,types,json,math
from pathlib import Path
R=Path(__file__).resolve().parents[1];S=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'02_src/review_matched_v1'));import run as e
import torch
from torch.nn import functional as F
from v4_model import record_mean
P=json.loads((S/'protocol.json').read_text());e.P=P;e.SOURCE=S;e.RUN=R/'05_runs/word_revision_v031';e.EXPORT=R/'06_reports/export/word_revision_v031'
oldmake=e.make;oldforward=e.forward;original_export=e.export;directory=e.directory

def structure_forward(self,deep,highres,phases,records,n_records):
    enhanced=deep if self.variant=='without_cross' else self.cross(deep,phases,records)
    g=record_mean(enhanced.mean((2,3)),records,n_records);heat_logits=self.heatmap(deep)
    if self.variant=='without_local':return self.residual(g).flatten(),heat_logits
    heat=F.interpolate(heat_logits.sigmoid(),(224,224),mode='bilinear',align_corners=False);scores=F.avg_pool2d(heat,56,56).flatten(1)
    patches=[];indices=[]
    for record in range(n_records):
        valid=torch.where(records==record)[0];stained=valid[phases[valid]!=0]
        for index in (stained if len(stained) else valid):
            for cell in scores[index].topk(4,sorted=True).indices:
                row,col=int(cell)//4,int(cell)%4;crop=highres[index:index+1,:,row*96:(row+1)*96,col*96:(col+1)*96]
                patches.append(F.interpolate(crop,(112,112),mode='bilinear',align_corners=False));indices.append(record)
    l=record_mean(self.local(torch.cat(patches)),torch.tensor(indices,device=records.device),n_records)
    return self.residual(g+l).flatten(),heat_logits

def attach(model,variant):
    model.structure.variant=variant;model.structure.forward=types.MethodType(structure_forward,model.structure)

def make(task,variant,fold,seed):
    args=oldmake(task,'full',fold,seed);attach(args[0],variant);return args

def forward(model,batch,task,variant,weight=None):
    attach(model,variant);return oldforward(model,batch,task,'full',weight)

def audit(smoke=False):
    checks=[]
    for f in ([0] if smoke else P['folds']):
      for seed in ([2026] if smoke else P['seeds']):
       for v in P['variants']:
        q=json.loads((directory('classification',v,f,seed,smoke)/'train_metrics.json').read_text());base=json.loads((R/f'05_runs/review_matched_v1/fits/classification/full/seed{seed}/fold{f}/train_metrics.json').read_text())
        assert q['initial_core_sha256']==base['initial_core_sha256'] and q['first_batch']==base['first_batch']
        assert all(h['updates']>0 and math.isfinite(h['validation']['AUROC']) for h in q['history'])
        checks.append({'variant':v,'fold':f,'seed':seed,'initialization_batch_updates_verified':True})
    e.save(e.RUN/('SMOKE_PASSED.json' if smoke else 'MATCHING_AUDIT.json'),checks)

def export():
    outputs={};variants=P['variants'][:]
    for variant in variants:
      for comparator in ['heatmap','full']:
        def mapped(task,v,f,s,smoke=False):
            if v=='full':return directory(task,variant,f,s)
            folder='deadline_roi_v1/fits/classification/roi_core' if comparator=='heatmap' else 'review_matched_v1/fits/classification/full'
            return R/f'05_runs/{folder}/seed{s}/fold{f}'
        e.directory=mapped;P['variants']=['core','full'];original_export();outputs[variant+'_minus_'+comparator]=json.loads((e.EXPORT/'summary.json').read_text())
    P['variants']=variants;e.directory=directory;e.save(e.EXPORT/'components_summary.json',outputs)

def contract():
    # Both variants preserve baseline probability at initialization and heatmap gradients.
    e.setup(2026);model=e.StrongClassifier().cuda().eval();x=torch.randn(2,3,224,224,device='cuda');high=torch.randn(2,3,384,384,device='cuda');ids=torch.zeros(2,dtype=torch.long,device='cuda');phases=torch.tensor([1,2],device='cuda')
    with torch.no_grad():base=model(x,ids,1)['probability']
    for v in P['variants']:
      attach(model,v);out=model(x,ids,1,enabled=True,highres=high,phases=phases);assert torch.allclose(out['probability'],base,atol=1e-6);assert out['heat_logits'].shape==(2,1,7,7)
      model.zero_grad();out['heat_logits'].sum().backward();assert model.structure.heatmap.weight.grad is not None
    del model;torch.cuda.empty_cache()

e.make=make;e.forward=forward;e.audit=audit;e.export=export
if __name__=='__main__':
 e.RUN.mkdir(exist_ok=True,parents=True)
 try:
  with (e.RUN/'runner.lock').open('a') as lock:
   e.fcntl.flock(lock,e.fcntl.LOCK_EX|e.fcntl.LOCK_NB);e.release()
   if '--smoke' in sys.argv:
    contract()
    for v in P['variants']:e.fit('classification',v,0,2026,True)
    audit(True)
   else:
    assert (e.RUN/'SMOKE_PASSED.json').exists()
    if not (e.RUN/'outer_gate.json').exists():
     for spec in e.specs():e.fit(*spec)
     audit();e.save(e.RUN/'outer_gate.json',{'training_closed':True,'fits':30})
    e.outer();export();e.save(e.RUN/'COMPLETE.json',{'fits':30})
 except Exception as ex:
  e.save(e.RUN/'FAILED.json',{'error':str(ex),'traceback':e.traceback.format_exc()});raise
