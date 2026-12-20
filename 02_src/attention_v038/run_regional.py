"""Run the fixed protocol with the legacy grouped training code."""
from pathlib import Path
import sys
import os
import json

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'attention_v034'))
import train as prior
from regional import attach
import report

e=prior.e
P=json.loads((HERE/'protocol.json').read_text())
ROOT=prior.ROOT
RUN=ROOT/'05_runs'/P['name']
OUT=ROOT/'06_reports/export'/P['name']
TASK='classification'
base_make=prior.make
base_release=e.release


def make(task,variant,fold,seed):
    model,opt,schedule,loaders,weight=base_make(task,variant,fold,seed)
    # Replacing the layer requires rebinding the optimizer's structure group.
    live={id(p) for p in model.parameters()}
    groups=[g for g in opt.param_groups if any(id(p) not in live for p in g['params'])]
    assert len(groups)==1
    group=groups[0]
    group['params']=[p for p in group['params'] if id(p) in live]+list(model.structure.cross.parameters())
    params=[id(p) for g in opt.param_groups for p in g['params']]
    assert set(params)==live and len(params)==len(live)
    return model,opt,schedule,loaders,weight


def check(variant,f,s,smoke=False):
    directory=e.directory(TASK,variant,f,s,smoke)
    rec=json.loads((directory/'train_metrics.json').read_text())
    assert rec['release_sha256']==e.verify_release()
    assert rec['checkpoint_sha256']==e.sha(directory/'model.pt')
    assert all(h['updates']>0 for h in rec['history'])
    base='attention_v034/fits/classification/pair_without_cross' if variant.startswith('pair_') else 'word_revision_v031/fits/classification/without_cross'
    ref=json.loads((ROOT/f'05_runs/{base}/seed{s}/fold{f}/train_metrics.json').read_text())
    assert rec['initial_core_sha256']==ref['initial_core_sha256']
    assert rec['first_batch']==ref['first_batch']
    return rec


def configure():
    prior.HERE,prior.P,prior.RUN,prior.OUT=HERE,P,RUN,OUT
    prior.attach,prior.make,prior.check=attach,make,check
    prior.configure()
    report.P=P
    RUN.mkdir(parents=True,exist_ok=True)
    dependencies=[HERE.parent/path for path in ('attention_v034/train.py','attention_v034/report.py',
                   'attention_v034/models.py','review_matched_v1/run.py','review_matched_v1/review_metrics.py')]
    ext={str(p.relative_to(ROOT)):e.sha(p) for p in dependencies}
    marker=RUN/'dependencies.json'
    if marker.exists():
        assert ext==json.loads(marker.read_text())
    else:
        e.save(marker,ext)


def summarize():
    result={}
    for scope,n,other in [('all',580,['original','without_cross','resnet18','all_guided']),
                          ('pair',415,['pair_original','pair_without_cross','pair_mmtc','pair_guided'])]:
        regional,uniform=scope+'_regional',scope+'_uniform'
        frames={k:report.predictions(k) for k in [regional,uniform]}
        report.P=json.loads((HERE.parent/'attention_v034/protocol.json').read_text())
        frames.update({k:report.predictions(k) for k in other})
        report.P=P
        contrasts=[(regional,k) for k in [uniform]+other]+[(uniform,k) for k in other]
        result[scope]=report.evaluate(frames,contrasts,n)
        result[scope]['seed_auroc']={k:[float(report.roc_auc_score(d.label,d.probability))
                                    for s,d in df.groupby('seed')] for k,df in frames.items()}
    e.save(OUT/'results.json',result)
    e.save(RUN/'COMPLETE.json',dict(fits=60,summary=e.sha(OUT/'results.json')))
    e.save(OUT/'COMPLETE.json',dict(fits=60,summary=e.sha(OUT/'results.json')))


def run(smoke_only):
    configure()
    with (RUN/'runner.lock').open('a') as lock:
        e.fcntl.flock(lock,e.fcntl.LOCK_EX|e.fcntl.LOCK_NB)
        base_release()
        if not (RUN/'SMOKE_PASSED.json').exists():
            for v in P['variants']:
                e.fit(TASK,v,0,2026,True)
                prior.predict(v,0,2026,True)
            e.save(RUN/'SMOKE_PASSED.json',dict(variants=P['variants'],validation_only=True))
        if smoke_only:
            return
        if not (RUN/'outer_gate.json').exists():
            for v in P['variants']:
                for s in P['seeds']:
                    for f in P['folds']:
                        e.fit(TASK,v,f,s)
                        check(v,f,s)
                e.save(RUN/(v+'_frozen.json'),dict(fits=15,release=e.verify_release()))
            e.save(RUN/'outer_gate.json',dict(training_closed=True,fits=60))
        for _,v,f,s in e.specs():
            prior.predict(v,f,s)
        summarize()


if __name__=='__main__':
    os.umask(0o077)
    try:
        run('--smoke' in sys.argv)
    except Exception:
        e.save(RUN/'FAILED.json',dict(traceback=e.traceback.format_exc()))
        raise
