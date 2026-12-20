"""Tests of paired bootstrap, coverage, geometry, and overlap conventions."""
import torch, numpy as np, pandas as pd
from scoring import *
def test_masks():
    a=torch.zeros((3,1,224,224))
    a[:,0,0,:2]=1
    p=a.clone()
    p[1,0,0,1]=0
    p[2]=0
    r=stats(p,a)
    np.testing.assert_allclose(r.dice,[1,2/3,0])
    np.testing.assert_allclose(r.iou,[1,.5,0])
    np.testing.assert_allclose(r.recall,[1,.5,0])
    assert r.precision.tolist()==[1,1,0]

def test_boot():
    i=np.arange(1044)
    rows=pd.concat([pd.DataFrame(dict(group=i%524,id=i,seed=s,fold=i%524%5,target_pixels=i+1,
                      dice=.78,iou=.65,precision=.7,accuracy=.9,recall=.8)) for s in SEEDS])
    control=rows.assign(dice=.74,iou=.61)
    assert abs(summary(rows)['dice']['mean']-.78)<1e-8
    result=paired(rows,control.sample(frac=1,random_state=1))
    assert passed(result)
    for k in ('iou','dice'):
        np.testing.assert_allclose(result[k]['delta_ci'],[.04,.04])
    result['dice']['delta']=.03
    assert not passed(result)
    try:paired(rows,control.iloc[:-1])
    except AssertionError:pass
    else:raise AssertionError('partial control accepted')
def test_pairs():
    from seg_data import setup,Split,metric
    setup(2026)
    for f in range(5):
        val=Split(f,'val')
        assert set(val.frame.fold)=={(f+1)%5}
        indices=val.other[val.ok]
        assert torch.equal(val.other[indices],torch.where(val.ok)[0])
        assert torch.equal(val.c[val.ok],val.x[indices])
        assert (val.phase[indices]!=val.phase[val.ok]).all()
        assert (val.frame.case_id.values[val.ok.cpu().numpy()]==val.frame.case_id.values[indices.cpu().numpy()]).all()
        assert (metric(val.y,val.y)==1).all()
if __name__=='__main__':
    test_masks()
    test_boot()
    test_pairs()
    print('All scoring and partition tests passed')

