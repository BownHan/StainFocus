"""Two prespecified four-fold refit summaries. All probabilities stay on the host."""
from evaluate import *
from refit import development
def read_cpu(stage,name,seed,fold,ids):
    path=location(stage,name,seed,fold)
    if stage in ('refit','adapt'):
        receipt=OUT/stage/f'{name}_{seed}_{fold}.json'
        meta=json.loads(receipt.read_text())
        assert digest(path)==meta['prediction']
        assert digest(receipt.with_suffix('.pt'))==meta['weights']
        assert digest(SRC/(stage+'.py'))==meta['script']
    x=torch.load(path,map_location='cpu',weights_only=True)
    assert x['ids']==ids and x['sha']==source()
    return x['prob']
class Labels:
    def __init__(self,fold):
        frame,_=data()
        idx=frame.fold==fold
        self.frame=frame[idx].reset_index(drop=True)
        raw=torch.load(CACHE,weights_only=True,mmap=True)
        assert raw['source']==source()
        self.y=raw['y'][idx.to_numpy(),None]
def evaluate_refit(mode):
    assert mode in ('adapt','refit')
    setup(2026)
    verify()
    rows={k:[] for k in ['paper_core','flip_core','flip_full','refined','ensemble_core','ensemble_full']}
    for f in range(5):
        d=Labels(f)
        base=[]
        prop=[]
        for s in SEEDS:
            ids=d.frame.image_id.tolist()
            stage='adapt' if mode=='adapt' else 'outer'
            core,a=[read_cpu(stage,k,s,f,ids) for k in ('core','full')]
            b,c=[read_cpu('refit',k,s,f,ids) for k in ('head','large')]
            score=.5*a+.25*(b+c)
            base.append(core)
            prop.append(score)
            rows['paper_core'].append(original(d,s,f,'core'))
            for name,p in [('flip_core',core),('flip_full',a),('refined',score)]:
                rows[name].append(indexed(p,d,s,f))
        for name,values in [('ensemble_core',base),('ensemble_full',prop)]:
            rows[name].append(indexed(torch.stack(values).mean(0),d,0,f))
    frames={k:pd.concat(v,ignore_index=True) for k,v in rows.items()}
    answer={k:summary(v) for k,v in frames.items() if not k.startswith('ensemble')}
    for k in ['ensemble_core','ensemble_full']:
        tab=frames[k]
        assert len(tab)==tab.id.nunique()==1044 and tab.group.nunique()==524
        answer[k]={a:float(tab[a].mean()) for a in KEYS}
    contrasts={}
    for key,other in [('paper','paper_core'),('flipped','flip_core'),('full','flip_full')]:
        contrasts[key]=paired(frames['refined'],frames[other])
    contrasts['ensemble']=paired(frames['ensemble_full'],frames['ensemble_core'],ensemble=True)
    original_mean=frames['paper_core'].groupby(['id','fold','group','target_pixels'],as_index=False)[['dice','iou']].mean()
    original_mean['seed']=0
    contrasts['ensemble_vs_paper']=paired(frames['ensemble_full'],original_mean,ensemble=True)
    for k,v in frames.items():v.to_csv(OUT/mode/f'{k}_restricted.csv',index=False)
    report=dict(mode=mode,results=answer,contrasts=contrasts,passed={k:passed(c) for k,c in contrasts.items()},
        manifest_sha=digest(OUT/mode/'run.json'),images=1044,groups=524,weights=[.5,.25,.25])
    save(OUT/(mode+'_summary.json'),report)
    print(mode,report['passed'])
if __name__=='__main__':evaluate_refit(sys.argv[1])
