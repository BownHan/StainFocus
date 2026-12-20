"""Lock once, score all folds, then export only aggregate performance."""
from cache_predictions import *
from scoring import *
from compare import options
import fcntl

def lock():
    manifest=OUT/'frozen.json'
    assert not manifest.exists()
    checkpoints={}
    for s in SEEDS:
        for f in range(5):
            for name in ('head','large'):
                folder=OUT/f'{name}4_s{s}_f{f}'
                sha=digest(folder/'best.pt')
                assert sha==json.loads((folder/'ready.json').read_text())['digest']
                checkpoints[folder.name]=sha
    validation=json.loads((OUT/'validation_summary.json').read_text())
    allowed=['base','large','both','balanced','tilt']
    choice={}
    for fold in range(5):
        rows=[r for r in validation['validation'] if r['fold']==fold]
        assert sorted(r['seed'] for r in rows)==list(SEEDS)
        choice[str(fold)]=max(allowed,key=lambda k:sum(sum(r['metrics'][k]) for r in rows))
    save(manifest,dict(choice=choice,selection='Within each fold, maximum sum of mean validation Dice and IoU across seeds among predefined combinations containing StainFocus',
        validation=validation['mean'],threshold=.5,checkpoints=checkpoints,
        code={p.name:digest(p) for p in SRC.glob('*.py')},source=source(),
        seeds=SEEDS,folds=list(range(5)),replicates=5000,criteria='Both point differences above 0.03 and paired lower bounds above 0',
        primary='mean of three complete, pooled, five-fold results',secondary='average probabilities across seeds for both models',
        origin='Development cohort reused. Estimates conditional on fitted models.'))
    print('locked',choice,flush=True)
def verify():
    frozen=json.loads((OUT/'frozen.json').read_text())
    assert frozen['source']==source()
    for name,sha in frozen['code'].items():assert digest(SRC/name)==sha
    for name,sha in frozen['checkpoints'].items():assert digest(OUT/name/'best.pt')==sha
    return frozen
def indexed(prob,d,seed,fold):
    v=stats(prob,d.y)
    v['id']=d.frame.image_id
    v['group']=d.frame.identity_key
    v['fold']=fold
    v['seed']=seed
    return v
def original(d,seed,fold,arm):
    loc=OLD/arm/f'seed{seed}/fold{fold}'
    path=loc/'outer_predictions_restricted.csv'
    receipts=json.loads((loc/'outer_receipt.json').read_text())
    assert receipts['prediction_sha256']==digest(path)
    frame=pd.read_csv(path)
    assert set(frame.id)==set(d.frame.image_id) and len(frame)==len(d.frame)
    assert (frame.fold==fold).all() and (frame.seed==seed).all()
    frame['precision']=frame.tp/frame.predicted_pixels.clip(lower=1)
    frame['recall']=frame.tp/frame.target_pixels
    frame['accuracy']=1-(frame.predicted_pixels+frame.target_pixels-2*frame.tp)/(224**2)
    return frame
def evaluate():
    frozen=verify()
    choice=frozen['choice']
    names=['paper_core','paper_full','flip_core','flip_full','refined','ensemble_core','ensemble_full']
    rows={k:[] for k in names}
    for f in range(5):
        d=Split(f,'outer')
        base=[]
        prop=[]
        for s in SEEDS:
            core,a,b,c=[read('outer',k,s,f,d) for k in ('core','full','head','large')]
            score=options(a,b,c)[choice[str(f)]]
            base.append(core)
            prop.append(score)
            rows['paper_core'].append(original(d,s,f,'core'))
            rows['paper_full'].append(original(d,s,f,'full'))
            for name,p in [('flip_core',core),('flip_full',a),('refined',score)]:
                rows[name].append(indexed(p,d,s,f))
        for name,values in [('ensemble_core',base),('ensemble_full',prop)]:
            rows[name].append(indexed(torch.stack(values).mean(0),d,0,f))
    frames={k:pd.concat(v,ignore_index=True) for k,v in rows.items()}
    res={k:summary(v) for k,v in frames.items() if not k.startswith('ensemble')}
    for k in ['ensemble_core','ensemble_full']:
        tab=frames[k]
        assert len(tab)==tab.id.nunique()==1044 and tab.group.nunique()==524
        res[k]={a:float(tab[a].mean()) for a in KEYS}
    for name,target in [('paper_core',(.7570,.6526)),('paper_full',(.7590,.6557))]:
        assert tuple(round(res[name][k]['mean'],4) for k in ('dice','iou'))==target
    contrasts={}
    for key,other in [('paper','paper_core'),('flipped','flip_core'),('original','paper_full')]:
        contrasts[key]=paired(frames['refined'],frames[other])
    contrasts['ensemble']=paired(frames['ensemble_full'],frames['ensemble_core'],ensemble=True)
    # Secondary comparison of a fixed ensemble with the published single-model procedure.
    # Average the three reference scores per image before bootstrapping.
    original_mean=frames['paper_core'].groupby(['id','fold','group','target_pixels'],as_index=False)[['dice','iou']].mean()
    original_mean['seed']=0
    contrasts['ensemble_vs_paper']=paired(frames['ensemble_full'],original_mean,ensemble=True)
    for k,v in frames.items():v.to_csv(OUT/'outer'/f'{k}_restricted.csv',index=False)
    report=dict(selection=choice,results=res,contrasts=contrasts,passed={k:passed(c) for k,c in contrasts.items()},
        manifest_sha=digest(OUT/'frozen.json'),images=1044,groups=524)
    save(OUT/'summary.json',report)
    print('Final',json.dumps(report['passed']),flush=True)
if __name__=='__main__':
    guard=open(OUT/'evaluation.lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (OUT/'frozen.json').exists():lock()
    verify()
    cache('outer')
    evaluate()

