"""Native independent comparators and deterministic disjoint-window unpooling."""
from pathlib import Path
import json,hashlib
import torch
from torch import nn
import classifiers,segmenters
from data import mean_probability


def disjoint_unpool(x,indices,size):
    # Pool windows are 2x2, stride2, no overlap: indices are unique per channel.
    flat=x.new_zeros((x.shape[0],x.shape[1],size[-2]*size[-1]))
    return flat.scatter(2,indices.flatten(2),x.flatten(2)).reshape(size)


class DeterministicSegNet(segmenters.SegNetVGG19):
    def forward(self,x):
        sizes=[];indices=[]
        for layer in self.encoder:
            x=layer(x);sizes.append(x.shape)
            x,index=torch.nn.functional.max_pool2d(x,2,return_indices=True);indices.append(index)
        for j,layer in enumerate(self.decoder):
            i=4-j;x=layer(disjoint_unpool(x,indices[i],sizes[i]))
        return self.output(x)


class Independent(nn.Module):
    def __init__(self,task,name,fold=0,seed=2026):
        super().__init__();self.task=task;self.name=name
        self.core=classifiers.build(name) if task=='classification' else (DeterministicSegNet() if name=='segnet_vgg19' else segmenters.build(name))
        self.roi=None
        if name=='vgg16_bn':
            self.core.avgpool=FixedSevenIdentity()
        if name=='kim2022_roi_channel_r50_adapt':
            self.roi=segmenters.ResNet34UNet()
            p=Path(__file__).resolve().parents[2]/f'05_runs/review_matched_v1/fits/segmentation/core/seed{seed}/fold{fold}/model.pt'
            receipt=json.loads((p.parent/'train_metrics.json').read_text())
            assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['checkpoint_sha256']
            state=torch.load(p,map_location='cpu',weights_only=True)
            self.roi.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('core.')})
            self.roi.requires_grad_(False);self.roi.eval()
    def forward(self,x,records=None,n_records=None):
        if self.roi is not None:
            self.roi.eval()
            with torch.no_grad():roi=(self.roi(x).float().sigmoid()>=.5).to(x.dtype)
            x=torch.cat([x,roi],1)
        value=self.core(x)
        return mean_probability(value,records,n_records) if self.task=='classification' else value
    def training_statistics(self):
        if self.task=='classification':
            for module in self.core.modules():
                if isinstance(module,nn.modules.batchnorm._BatchNorm):module.eval()
    def optimizer(self):
        if self.task=='classification':
            opt=classifiers.optimizer(self.core,self.name)
            for group in opt.param_groups:group['weight_decay']=.01
            return opt
        return torch.optim.AdamW(self.core.parameters(),lr=3e-4,weight_decay=.001)


class FixedSevenIdentity(nn.Identity):
    """Exact VGG adaptive-pool replacement only when input is already 7x7."""
    def forward(self,x):
        if x.shape[-2:] != (7,7):raise ValueError('Identity pool requires fixed 7x7 VGG features')
        return x
