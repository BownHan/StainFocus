"""Independent check from held-out pixel counts, including all group and seed assignments."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from seg_data import data, OUT, digest, SRC

def audit():
    frame,_=data()
    ref=frame.set_index('image_id')
    summary=json.loads((OUT/'adapt_summary.json').read_text())
    for stage in ['adapt','refit']:
        config=json.loads((OUT/stage/'run.json').read_text())
        assert config['script']==digest(SRC/(stage+'.py'))
        assert config['weights']==[.5,.25,.25] and config['threshold']==.5
        for seed in config['seeds']:
            for fold in config['folds']:
                arms=('core','full') if stage=='adapt' else ('head','large')
                rows=[json.loads((OUT/stage/f'{arm}_{seed}_{fold}.json').read_text()) for arm in arms]
                if stage=='adapt':assert rows[0]['order']==rows[1]['order']
                for arm,row in zip(arms,rows):
                    assert row['weights']==digest(OUT/stage/f'{arm}_{seed}_{fold}.pt')
                    assert row['prediction']==digest(OUT/stage/f'{arm}_{seed}_{fold}_restricted.pt')
    values={}
    for key in ('paper_core','flip_core','flip_full','refined'):
        a=pd.read_csv(OUT/'adapt'/f'{key}_restricted.csv')
        assert a.shape[0]==3132 and not a.duplicated(['id','seed']).any()
        assert (a.fold.values==ref.loc[a.id,'fold'].values).all()
        assert (a.group.values==ref.loc[a.id,'identity_key'].values).all()
        tp=a.tp.values
        pos=a.predicted_pixels.values
        truth=a.target_pixels.values
        assert np.all(truth>0) and np.all((tp<=pos)&(tp<=truth))
        recalculated={'dice':2*tp/(pos+truth),'iou':tp/(pos+truth-tp),
                      'accuracy':(224**2-truth-pos+2*tp)/(224**2),
                      'precision':tp/np.maximum(1,pos),'recall':tp/truth}
        for metric,s in recalculated.items():
            np.testing.assert_allclose(a[metric],s,atol=1e-10)
            v=summary['results'][key][metric]
            byseed=a.groupby('seed')[metric].mean()
            np.testing.assert_allclose([v['mean'],v['sd']],[byseed.mean(),byseed.std()],atol=1e-10)
        values[key]=a.set_index(['id','seed','group','fold'])[['dice','iou']]
    for contrast,baseline in [('paper','paper_core'),('flipped','flip_core'),('full','flip_full')]:
        x=values['refined']
        diff=x-values[baseline].reindex(x.index)
        groups=diff.groupby(level='group',sort=False)
        g=groups.sum().values
        n=groups.size().values
        assert len(n)==524
        draws=np.random.default_rng(20261126).integers(len(n),size=(5000,len(n)))
        weights=np.array([np.bincount(idx,minlength=len(n)) for idx in draws])
        intervals=np.percentile((weights@g)/(weights@n)[:,None],[2.5,97.5],axis=0)
        for i,k in enumerate(['dice','iou']):
            actual=summary['contrasts'][contrast][k]
            np.testing.assert_allclose(intervals[:,i],actual['delta_ci'],atol=1e-10)
            np.testing.assert_allclose(diff[k].mean(),actual['delta'],atol=1e-10)
        print(contrast,'mean gain',diff.mean().values,'intervals',intervals.tolist())
    print('Verified 60 checkpoint and probability pairs, 3132 rows per method, 524 groups.')
if __name__=='__main__':audit()
