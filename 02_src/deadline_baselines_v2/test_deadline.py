import os,sys,importlib.util
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TORCH_CUDNN_V8_API_DISABLED']='1'
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'02_src/deadline_baselines_v2'))
import run_baselines as b
import torch
from torch import nn
torch.use_deterministic_algorithms(True)
x=torch.randn(2,512,7,7,requires_grad=True)
y=nn.AdaptiveAvgPool2d((7,7))(x);g=torch.randn_like(y);dy=torch.autograd.grad(y,x,g)[0]
z=b.models.FixedSevenIdentity()(x);dz=torch.autograd.grad(z,x,g)[0]
assert torch.equal(y,z) and torch.equal(dy,dz)
a=x.detach().cuda().requires_grad_();b.models.FixedSevenIdentity()(a).sum().backward();assert torch.equal(a.grad,torch.ones_like(a))
try:b.models.FixedSevenIdentity()(torch.zeros(1,512,8,8));raise AssertionError('invalid accepted')
except ValueError:pass
# Actual VGG convolution dimensions are 7x7 for the fixed 224 input.
from torchvision.models import vgg16_bn
v=vgg16_bn(weights=None).features.eval()
with torch.no_grad():assert v(torch.zeros(1,3,224,224)).shape[-2:]==(7,7)
del v
sys.path.insert(0,str(R/'02_src/deadline_roi_v1'));import run_roi as q
m,opt,_,loaders,w=q.make('classification','roi_core',0,2026);batch=next(iter(loaders[0]));m.eval()
with torch.no_grad():
 out,_,_,_=q.forward(m,batch,'classification','roi_core')
 with torch.autocast('cuda'):native=m(batch[0].cuda(),batch[1].cuda(),len(batch[2]),enabled=False)['probability']
 assert torch.equal(out['probability'],native)
_,loss,_,_=q.forward(m,batch,'classification','roi_core',w);loss.backward()
assert m.structure.heatmap.weight.grad is not None and torch.isfinite(m.structure.heatmap.weight.grad).all() and m.structure.heatmap.weight.grad.abs().sum()>0
assert m.core.layer4[0].conv1.weight.grad.abs().sum()>0
assert all(p.grad is None for p in m.structure.cross.parameters())
assert all(p.grad is None for p in m.structure.local.parameters())
q.e.close_loaders(loaders)
print('PASS VGG forward/backward equivalence, 224-to-7 shape, CUDA strict determinism, ROI inference equality and auxiliary gradient isolation')
