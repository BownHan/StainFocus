"""Cross-stain attention over four local crops per stain, with a uniform control."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from v4_model import record_mean


class RegionalFusion(nn.Module):
    def __init__(self,uniform):
        super().__init__()
        self.uniform=uniform
        self.metric=nn.Linear(512,64,bias=False)
        self.readout=nn.Linear(512*5,1,bias=False)
        nn.init.zeros_(self.readout.weight)

    def weights(self,patch,cell,heat):
        # The control suppresses the pair scores before softmax.
        xy=torch.stack((cell//4,cell%4),dim=-1).float()
        dist=(xy[:,0,:,None]-xy[:,1,None,:]).square().sum(-1)
        emb=F.normalize(self.metric(patch).float(),dim=-1)
        score=6*(emb[:,0]@emb[:,1].transpose(1,2))-dist/4
        prior=(.05+heat.detach().float()).log()
        score=score+prior[:,0,:,None]+prior[:,1,None,:]
        if self.uniform:
            score=score*0
        return score.flatten(1).softmax(-1).view(-1,4,4)

    def forward(self,patch,cell,heat,deep,roi):
        with torch.autocast(device_type=patch.device.type,enabled=False):
            # Per-token normalization bounds the contribution of either encoder.
            patch=F.layer_norm(patch.float(),(512,))
            w=self.weights(patch,cell,heat)
            a,b=patch[:,0],patch[:,1]
            u=(a*w.sum(2)[...,None]).sum(1)
            v=(b*w.sum(1)[...,None]).sum(1)
            diff=((a[:,:,None]-b[:,None,:]).abs()*w[...,None]).sum((1,2))
            mask=roi.detach().float().flatten(2).clamp_min(.001)
            mask=mask/mask.sum(-1,keepdim=True)
            spatial=(deep.float().flatten(3)*mask[:,:,None,:]).sum(-1)
            region=F.layer_norm(spatial,(512,))
            features=torch.cat([u,v,diff,region.flatten(1)],dim=1)
            return self.readout(features).flatten()


def structure(self,deep,highres,phases,records,n_records):
    global_vector=record_mean(deep.mean((2,3)),records,n_records)
    logits=self.heatmap(deep)
    heat=F.interpolate(logits.sigmoid(),(224,224),mode='bilinear',align_corners=False)
    scores=F.avg_pool2d(heat,56,56).flatten(1)
    cells=scores.topk(4,sorted=True).indices
    views,paired,ix,images=[],[],[],[]
    rlist,plist=records.tolist(),phases.tolist()
    for record in range(n_records):
        valid=[j for j,r in enumerate(rlist) if r==record]
        stained=[j for j in valid if plist[j]!=0]
        selected=stained or valid
        if {plist[j] for j in stained}=={1,2}:
            assert len(stained)==2
            ordered=sorted(stained,key=lambda j:plist[j])
            paired.append(record)
            ix.append([len(views)+selected.index(j) for j in ordered])
            images.append(ordered)
        views.extend(selected)
    view=torch.as_tensor(views,device=records.device)
    # Gather 96-square cells in the same view / top-four order as the reference.
    blocks=highres.unfold(2,96,96).unfold(3,96,96).permute(0,2,3,1,4,5)
    sel=cells[view]
    crops=blocks[view[:,None],sel//4,sel%4].reshape(-1,3,96,96)
    patches=F.interpolate(crops,(112,112),mode='bilinear',align_corners=False)
    local=self.local(patches)
    pooled=record_mean(local,records[view].repeat_interleave(4),n_records)
    delta=self.residual(global_vector+pooled).flatten()
    if paired:
        ids=torch.tensor(images,device=records.device)
        indices=torch.tensor(ix,device=records.device)
        loc=local.view(-1,4,512)[indices]
        extra=self.cross(loc,cells[ids],scores[ids].gather(-1,cells[ids]),deep[ids],logits[ids].sigmoid())
        # No repeated records. Explicit incidence matrix avoids duplicate CUDA writes.
        incidence=F.one_hot(torch.tensor(paired,device=records.device),n_records).float()
        with torch.autocast(device_type=deep.device.type,enabled=False):
            delta=delta.float()+incidence.T@extra
    return delta,logits


def attach(model,variant):
    if variant not in ('regional','uniform'):
        raise ValueError(variant)
    with torch.random.fork_rng(devices=[]):
        model.structure.cross=RegionalFusion(variant=='uniform').to(next(model.parameters()).device)
    model.structure.forward=MethodType(structure,model.structure)
