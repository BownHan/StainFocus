import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
import torch
import numpy as np
from train import e
from models import spatial_exchange, ImageFusion
from v4_model import CrossViewSidecar
from report import score_draws, roc_auc_score, average_precision_score

def test():
    e.setup(2026)
    layer = CrossViewSidecar().to(DEVICE)
    x = torch.randn(5,512,7,7,device=DEVICE,requires_grad=True)
    phases = torch.tensor([1,2,0,1,2],device=DEVICE)
    ids = torch.tensor([0,0,0,1,2],device=DEVICE)
    h = torch.randn(5,1,7,7,device=DEVICE,requires_grad=True)
    stats = []
    out = spatial_exchange(layer,x,phases,ids,h,lambda i,j,w:stats.append(w))
    assert torch.equal(out[2:],x[2:])
    assert torch.allclose(stats[0].sum(-1),torch.ones_like(stats[0][:,:,0]))
    out.sum().backward()
    assert h.grad is None and layer.key.weight.grad.abs().sum()>0
    h2 = h.detach().clone()
    h2[1].zero_()
    alt = spatial_exchange(layer,x,phases,ids,h2)
    assert torch.equal(alt[1:],out[1:]) and not torch.equal(alt[0],out[0])
    net = ImageFusion().to(DEVICE).eval()
    a,b = (torch.randn(2,256,device=DEVICE) for _ in range(2))
    assert not torch.equal(net(a,b),net(a,b.flip(0)))
    assert not torch.equal(net(a,b),net(a.flip(0),b))
    y,p = np.array([0,0,1,1,0]),np.array([.1,.7,.7,.9,.95])
    w = np.array([[0,1,2,1,3],[1,2,1,1,0]])
    expected = [[fn(y,p,sample_weight=row) for fn in (roc_auc_score,average_precision_score)] for row in w]
    assert np.allclose(score_draws(y,p,w),expected)
    print("PASS: pair isolation, heat-prior direction, gradients, both AFM inputs, weighted tie handling")

if __name__=="__main__":
    test()
