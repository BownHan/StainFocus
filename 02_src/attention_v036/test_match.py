"""Synthetic tests. No clinical data access."""
from correspondence import match,describe,design,fit,apply,MODES
import numpy as np
import torch


def check():
    torch.manual_seed(123)
    n=15
    local=torch.randn(n,2,4,512)
    ix=torch.randint(0,16,(n,2,4))
    strength=torch.rand(n,2,4)
    w=match(local,ix,strength)
    assert torch.allclose(w.sum((1,2)),torch.ones(n))
    swapped=match(local.flip(1),ix.flip(1),strength.flip(1))
    assert torch.allclose(swapped,w.transpose(1,2),atol=1e-6)
    other=local.clone()
    other[1,1]*=-1
    assert torch.equal(w[2:],match(other,ix,strength)[2:])
    assert not torch.allclose(w[1],match(other,ix,strength)[1])
    p=dict(local=local,cell=ix,patch_heat=strength,deep=torch.randn(n,2,49,512),heat=torch.rand(n,2,49))
    feats=describe(p)
    tr=np.arange(10)
    label=tr%2
    for mode in MODES:
        x=design(feats,mode,tr)
        beta=fit(feats,mode,tr,label)
        changed={k:v.copy() for k,v in feats.items()}
        for z in changed.values():
            z[10:]+=20
        assert np.allclose(beta,fit(changed,mode,tr,label))
        base=np.linspace(.15,.95,20)
        ids=np.arange(n)
        out=apply(base,ids,x@beta,.2)
        assert np.array_equal(base[n:],out[n:])
        assert np.array_equal(base,apply(base,ids,x@beta,0))
        assert np.isfinite(out).all()
    print('PASS case isolation, stain swap, train-only scaling, missing phase and identity')


if __name__=='__main__':
    check()
