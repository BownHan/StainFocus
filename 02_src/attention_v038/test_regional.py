import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
"""Synthetic CUDA controls before fitting clinical examples."""
from run_regional import e,attach
from models import attach as reference
import torch


def main():
    e.setup(2026)
    model=e.StrongClassifier().to(DEVICE).eval()
    reference(model,'without_cross')
    x=torch.randn(5,3,224,224,device=DEVICE)
    hi=torch.randn(5,3,384,384,device=DEVICE)
    ids=torch.tensor([0,0,1,2,2],device=DEVICE)
    phase=torch.tensor([1,2,1,0,2],device=DEVICE)
    def predict():
        with torch.autocast('cuda', enabled=DEVICE=='cuda'):
            return model(x,ids,3,enabled=True,highres=hi,phases=phase)['probability']
    with torch.no_grad():
        model.structure.residual.weight.normal_(std=.001)
        y=predict()
        attach(model,'regional')
        assert torch.equal(y,predict())
        model.structure.cross.readout.weight.normal_(std=.001)
        z=predict()
        assert torch.equal(y[1:],z[1:]) and not torch.equal(y[:1],z[:1])
        hi[1].mul_(-1)
        alt=predict()
        assert torch.equal(z[1:],alt[1:]) and not torch.equal(z[:1],alt[:1])
    predict().sum().backward()
    g=model.structure.cross.metric.weight.grad
    assert torch.isfinite(g).all() and g.abs().sum()>0
    module=model.structure.cross
    h=torch.rand(3,2,4,device=DEVICE)
    v=torch.randn(3,2,4,512,device=DEVICE)
    loc=torch.randint(0,16,(3,2,4),device=DEVICE)
    w=module.weights(v,loc,h)
    assert torch.allclose(w.sum((1,2)),torch.ones(3,device=DEVICE))
    module.uniform=True
    assert torch.equal(module.weights(v,loc,h),torch.full_like(w,1/16))
    print("PASS zero-init, isolation, unpaired bypass, gradients and uniform weights")


if __name__=='__main__':
    main()
