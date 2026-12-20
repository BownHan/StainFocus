"""Add ROI-supervised native classifier with the frozen matched training engine."""
import sys,importlib.util,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];SOURCE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'02_src/review_matched_v1'))
spec=importlib.util.spec_from_file_location('matched_engine',ROOT/'02_src/review_matched_v1/run.py')
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
import torch
from v4_dual import weighted_probability_bce
old_make=e.make; old_forward=e.forward; old_release=e.release; old_export=e.export; old_directory=e.directory
P=json.loads((SOURCE/'protocol.json').read_text())
e.P=P;e.SOURCE=SOURCE;e.RUN=ROOT/'05_runs/deadline_roi_v1';e.EXPORT=ROOT/'06_reports/export/deadline_roi_v1'

def make(task,variant,fold,seed):
    model,opt,schedule,loaders,weight=old_make(task,'full',fold,seed)
    allowed={id(p) for p in model.core.parameters()}|{id(p) for p in model.structure.heatmap.parameters()}
    for p in model.structure.parameters():p.requires_grad_(id(p) in allowed)
    groups=[]
    for group in opt.param_groups:
        group['params']=[p for p in group['params'] if id(p) in allowed]
        if group['params']:groups.append(group)
    opt.param_groups=groups
    schedule=torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:.1+.9*.5*(1+e.math.cos(e.math.pi*ep/P['epochs'])))
    return model,opt,schedule,loaders,weight

def forward(model,batch,task,variant,weight=None):
    if variant!='roi_core':return old_forward(model,batch,task,variant,weight)
    x,index,y=batch[:3];deep=[]
    hook=model.core.layer4.register_forward_hook(lambda _m,_i,o:deep.append(o))
    try:
        with torch.autocast('cuda'):
            result=model(x.cuda(),index.cuda(),len(y),enabled=False)
            heat=model.structure.heatmap(deep[0])
    finally:hook.remove()
    loss=None
    if weight is not None:
        target=torch.nn.functional.interpolate(batch[5].cuda(),heat.shape[-2:],mode='area')
        loss=weighted_probability_bce(result['probability'],y.cuda(),weight)+.1*torch.nn.functional.binary_cross_entropy_with_logits(heat.float(),target)
    result['heat_logits']=heat
    return result,loss,y,x

def release():
    old_release()
    path=e.RUN/'engine_receipt.json';engine=ROOT/'02_src/review_matched_v1/run.py'
    record={'engine_sha256':e.sha(engine),'protocol_sha256':e.sha(SOURCE/'protocol.json')}
    if path.exists():assert json.loads(path.read_text())==record
    else:e.save(path,record)

def audit(smoke=False):
    checks=[]
    for fold in ([0] if smoke else P['folds']):
        for seed in ([2026] if smoke else P['seeds']):
            r=json.loads((old_directory('classification','roi_core',fold,seed,smoke)/'train_metrics.json').read_text())
            core=ROOT/f"05_runs/review_matched_v1/{'smoke' if smoke else 'fits'}/classification/core/seed{seed}/fold{fold}/train_metrics.json"
            c=json.loads(core.read_text())
            assert r['initial_core_sha256']==c['initial_core_sha256'] and r['first_batch']==c['first_batch']
            assert sum(x['updates'] for x in r['history'])>0
            checks.append({'fold':fold,'seed':seed,'matched_initialization_and_first_batch':True})
    e.save(e.RUN/('SMOKE_PASSED.json' if smoke else 'MATCHING_AUDIT.json'),{'checks':checks,'release_sha256':e.verify_release()})

def export():
    # Reuse the audited paired bootstrap with paths explicitly mapped to frozen comparators.
    actual=P['variants'];outputs={}
    for label,a,b in [('roi_minus_core','core','roi_core'),('full_minus_roi','roi_core','full')]:
        def mapped(task,v,fold,seed,smoke=False):
            source=a if v=='core' else b
            if source=='roi_core':return old_directory(task,source,fold,seed,smoke)
            return ROOT/f'05_runs/review_matched_v1/fits/{task}/{source}/seed{seed}/fold{fold}'
        e.directory=mapped;P['variants']=['core','full'];old_export()
        outputs[label]=json.loads((e.EXPORT/'summary.json').read_text())
    P['variants']=actual;e.directory=old_directory
    e.save(e.EXPORT/'summary.json',{'protocol':P,'comparisons':outputs})

e.make=make;e.forward=forward;e.release=release;e.audit=audit;e.export=export
if __name__=='__main__':
    e.RUN.mkdir(parents=True,exist_ok=True)
    try:
        with (e.RUN/'runner.lock').open('a') as lock:
            e.fcntl.flock(lock,e.fcntl.LOCK_EX|e.fcntl.LOCK_NB)
            release()
            if '--smoke' in sys.argv:
                e.fit('classification','roi_core',0,2026,True);audit(True)
            else:
                assert (e.RUN/'SMOKE_PASSED.json').exists()
                if not (e.RUN/'outer_gate.json').exists():
                    for item in e.specs():e.fit(*item)
                    audit();e.save(e.RUN/'outer_gate.json',{'fits':15,'release_sha256':e.verify_release(),'training_closed':True})
                e.outer()
            if '--smoke' not in sys.argv:
                e.save(e.RUN/'COMPLETE.json',{'fits':15,'summary_sha256':e.sha(e.EXPORT/'summary.json')})
    except Exception as exc:
        e.save(e.RUN/'FAILED.json',{'type':type(exc).__name__,'message':str(exc),'traceback':e.traceback.format_exc()});raise
