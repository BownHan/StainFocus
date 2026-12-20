"""Task-specific complete strong cores with zero-initialized structure extensions.

No parameter or learned context crosses tasks. A bundle is a fixed assembly of
two independently selected task models, not a shared-parameter joint network.
"""
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from classifiers import build
from data import mean_probability
from segmenters import ConvBlock, ResNet34UNet
from v4_model import CrossViewSidecar, record_mean


def weighted_probability_bce(probability, target, pos_weight):
    p = probability.clamp(1e-6, 1-1e-6)
    return -(pos_weight * target * p.log() + (1-target) * torch.log1p(-p)).mean()


@contextmanager
def read_encoder_in_eval(core):
    """Companion reads cannot update primary core BN or leave mode changed."""
    modes = {module: module.training for module in core.modules()}
    core.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes.items():
            module.training = mode


class ClassificationStructure(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = CrossViewSidecar()
        self.heatmap = nn.Conv2d(512, 1, 1)
        self.local = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.local.fc = nn.Identity()
        self.residual = nn.Linear(512, 1)
        nn.init.zeros_(self.residual.weight); nn.init.zeros_(self.residual.bias)

    def forward(self, deep, highres, phases, records, n_records):
        enhanced = self.cross(deep, phases, records)
        global_vector = record_mean(enhanced.mean((2,3)), records, n_records)
        heat_logits = self.heatmap(deep)
        heat = F.interpolate(heat_logits.sigmoid(), (224,224), mode='bilinear', align_corners=False)
        scores = F.avg_pool2d(heat,56,56).flatten(1)
        patches, indices = [], []
        for record in range(n_records):
            valid = torch.where(records==record)[0]
            stained = valid[phases[valid]!=0]
            for index in (stained if len(stained) else valid):
                for cell in scores[index].topk(4,sorted=True).indices:
                    row,col=int(cell)//4,int(cell)%4
                    crop=highres[index:index+1,:,row*96:(row+1)*96,col*96:(col+1)*96]
                    patches.append(F.interpolate(crop,(112,112),mode='bilinear',align_corners=False));indices.append(record)
        local_vector=record_mean(self.local(torch.cat(patches)),torch.tensor(indices,device=records.device),n_records)
        return self.residual(global_vector+local_vector).flatten(),heat_logits


class StrongClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=build('resnet18')
        with torch.random.fork_rng(devices=[]):
            self.structure=ClassificationStructure()

    def forward(self,images,records,n_records,*,enabled=False,highres=None,phases=None):
        features=[]
        handle=self.core.layer4.register_forward_hook(lambda _m,_a,y:features.append(y)) if enabled else None
        try:
            native_logits=self.core(images)
        finally:
            if handle is not None:handle.remove()
        base=mean_probability(native_logits,records,n_records)
        if not enabled:return {'probability':base,'base_probability':base,'heat_logits':None}
        if highres is None or phases is None:raise ValueError('Full classification requires image-only views/phase metadata')
        delta,heat=self.structure(features[0],highres,phases,records,n_records)
        # Enabled initial output is mathematically equal; logit round-trip has
        # floating point error. Disabled mode above is bitwise native mean-p.
        p=torch.sigmoid(torch.logit(base.clamp(1e-6,1-1e-6))+delta)
        return {'probability':p,'base_probability':base,'heat_logits':heat,'residual_logit':delta}


class SegmentationStructure(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross=CrossViewSidecar()
        self.context_projection=nn.Conv2d(512,16,1)
        self.refine=ConvBlock(32,16)
        self.residual=nn.Conv2d(16,1,1)
        nn.init.zeros_(self.residual.weight);nn.init.zeros_(self.residual.bias)

    def forward(self,deep,full,companion_deep,has_companion):
        # Pair attention uses the exact same Q/K/V mechanism as the historical
        # role; missing views fall back to own deep, never invented images.
        q=deep.flatten(2).transpose(1,2);k=companion_deep.flatten(2).transpose(1,2)
        a=((self.cross.query(q)@self.cross.key(k).transpose(-1,-2))/128**.5).softmax(-1)
        context=(a@self.cross.value(k)).transpose(1,2).reshape_as(deep)
        enhanced=deep+self.cross.gamma*context*has_companion[:,None,None,None]
        projected=F.interpolate(self.context_projection(enhanced),full.shape[-2:],mode='bilinear',align_corners=False)
        return self.residual(self.refine(torch.cat([full,projected],1)))


class StrongSegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=ResNet34UNet()
        with torch.random.fork_rng(devices=[]):self.structure=SegmentationStructure()

    def forward(self,images,*,enabled=False,companion_images=None,has_companion=None):
        if not enabled:return {'mask_logits':self.core(images),'residual_logits':None}
        if companion_images is None or has_companion is None:raise ValueError('Explicit real-companion metadata required')
        if has_companion.shape!=(len(images),) or has_companion.dtype!=torch.bool:raise ValueError('Boolean actual-companion flags required')
        deep=[];full=[]
        h1=self.core.layer4.register_forward_hook(lambda _m,_a,y:deep.append(y))
        h2=self.core.full.register_forward_hook(lambda _m,_a,y:full.append(y))
        try:base=self.core(images)
        finally:h1.remove();h2.remove()
        other=torch.zeros_like(deep[0])
        if has_companion.any():
            with read_encoder_in_eval(self.core):
                x=companion_images[has_companion]
                x=self.core.layer1(self.core.pool(self.core.stem(x)))
                x=self.core.layer2(x);x=self.core.layer3(x);x=self.core.layer4(x)
                other[has_companion]=x
        residual=self.structure(deep[0],full[0],other,has_companion)
        return {'mask_logits':base+residual,'base_mask_logits':base,'residual_logits':residual}


class DualTaskBundle(nn.Module):
    """Only an assembly container; it has no learned fusion across task cores."""
    def __init__(self,classifier,segmenter):
        super().__init__();self.classifier=classifier;self.segmenter=segmenter
        assert not ({id(p) for p in classifier.parameters()} & {id(p) for p in segmenter.parameters()})


def build_bundle(task_seed):
    # Each task starts at the SAME original standalone seed, rather than letting
    # construction of the first backbone consume the second decoder's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(task_seed)
        classifier=StrongClassifier()
        torch.random.default_generator.manual_seed(task_seed)
        segmenter=StrongSegmenter()
    return DualTaskBundle(classifier,segmenter)


def earliest_strict_max(history,key):
    if not history:raise ValueError('No validated epochs')
    values=[float(row[key]) for row in history]
    if not all(torch.isfinite(torch.tensor(values))):raise ValueError('Nonfinite validation score')
    return max(range(len(values)),key=lambda i:values[i])


def outer_gate_ready(status,required_tasks,*,parent_reviewed=False):
    if not parent_reviewed:return False
    return (set(status)==set(required_tasks) and
            all(row.get('stage')=='frozen' and row.get('checkpoint_sha256') and row.get('config_sha256')
                for row in status.values()))
