"""Cache image-only features from each frozen, fold-specific local classifier."""
import os
import sys
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'review_matched_v1'))
import run as env
import torch
import torch.nn.functional as F
sys.path.insert(0,str(HERE.parent))
from attention_v034.models import attach

RUN = ROOT/'05_runs/attention_v036'
EXPORT = ROOT/'06_reports/export/attention_v036'
SPECS = [(scope,s,f) for scope in ('all','pair') for s in range(2026,2029) for f in range(5)]


def folder(scope,s,f):
    previous = 'word_revision_v031' if scope=='all' else 'attention_v034'
    method = 'without_cross' if scope=='all' else 'pair_without_cross'
    return ROOT/f'05_runs/{previous}/fits/classification/{method}/seed{s}/fold{f}'


def inputs(scope):
    images,cases = env.data()
    if scope=='pair':
        images = images[images.phase.isin(['acetic','iodine'])]
        valid = images.groupby('case_id').phase.apply(lambda v:sorted(v)==['acetic','iodine'])
        cases = cases[cases.case_id.isin(valid[valid].index)]
        images = images[images.case_id.isin(cases.case_id)]
        assert (len(images),len(cases))==(830,415)
    return images,cases


def batches(images,cases):
    dataset = env.ClassStructureRecords(cases,images,False)
    # Never retain masks or outcomes in the feature cache.
    loader = env.DataLoader(dataset,batch_size=8,num_workers=4,collate_fn=env.class_structure_collate)
    return [(x,i,ids,hi,p) for x,i,_,ids,hi,_,p in loader]


@torch.no_grad()
def encode(model, batch):
    x,idx,ids,hi,phase=batch
    buf={}
    def hook(name):
        def store(m,inputs,out):
            buf[name]=out.detach()
        return store
    handles=[model.structure.local.register_forward_hook(hook('local')),
             model.core.layer4.register_forward_hook(hook('deep'))]
    try:
        with torch.autocast('cuda'):
            out=model(x.cuda(),idx.cuda(),len(ids),enabled=True,highres=hi.cuda(),phases=phase.cuda())
            heat=out['heat_logits'].sigmoid()
            scores=F.avg_pool2d(F.interpolate(heat,(224,224),mode='bilinear',align_corners=False),56,56).flatten(1)
            ix=scores.topk(4,sorted=True).indices
    finally:
        for h in handles:
            h.remove()
    # Local encoder output order follows the stained images in each examination.
    indices = []
    for i in range(len(ids)):
        v=(idx==i).nonzero().flatten()
        stained=v[phase[v]!=0]
        indices.extend((stained if len(stained) else v).tolist())
    local=buf['local'].view(len(indices),4,512)
    pairs=[]
    for i in range(len(ids)):
        views=[(idx.eq(i)&phase.eq(k)).nonzero().flatten() for k in (1,2)]
        if all(len(v)==1 for v in views):
            pairs.append((i,*[int(v.item()) for v in views]))
    result=dict(ids=ids,prob=out['probability'].float().cpu())
    if not pairs:
        return result,None
    chosen=torch.tensor(pairs)[:,1:]
    patch_idx=torch.tensor([[indices.index(j) for j in row] for row in chosen.tolist()])
    feat=dict(local=local[patch_idx],cell=ix[chosen],patch_heat=scores[chosen].gather(-1,ix[chosen]),
              deep=buf['deep'][chosen].flatten(3).transpose(2,3),heat=heat[chosen].flatten(2))
    feat={k:t.cpu() for k,t in feat.items()}
    feat['ids']=[ids[i] for i,_,_ in pairs]
    return result,feat


def path(scope,s,f):
    return RUN/'restricted'/scope/f'seed{s}_fold{f}.pt'


def main():
    os.umask(0o077)
    env.setup(2026)
    model=env.StrongClassifier().cuda().eval()
    attach(model,'without_cross')
    for scope in ('all','pair'):
        images,cases=inputs(scope)
        cached=[batches(images,cases[cases.fold==f]) for f in range(5)]
        for scenario,s,f in SPECS:
            if scenario!=scope:
                continue
            p=path(scope,s,f)
            p.parent.mkdir(parents=True,exist_ok=True)
            old=folder(scope,s,f)
            src=old/'model.pt'
            sha=env.sha(src)
            assert sha==json.loads((old/'train_metrics.json').read_text())['checkpoint_sha256']
            if p.exists():
                assert json.loads(p.with_suffix('.json').read_text())['sha']==env.sha(p)
                continue
            model.load_state_dict(torch.load(src,map_location='cpu',weights_only=True))
            raw=[encode(model,b) for group in cached for b in group]
            def collate(parts):
                return {k:(sum((r[k] for r in parts),[]) if k=='ids' else torch.cat([r[k] for r in parts]))
                        for k in parts[0]}
            data=collate([r for r,_ in raw])
            data['pairs']=collate([v for _,v in raw if v is not None])
            assert len(set(data['pairs']['ids']))==len(data['pairs']['ids'])==415
            assert len(set(data['ids']))==len(cases)
            torch.save(data,p.with_suffix('.tmp'))
            p.with_suffix('.tmp').replace(p)
            env.save(p.with_suffix('.json'),dict(sha=env.sha(p),checkpoint=sha,source=env.sha(__file__)))
            print(scope,s,f,len(data['ids']),flush=True)
        del cached
    env.save(RUN/'CACHE_READY.json',dict(fits=len(SPECS),source=env.sha(__file__)))


if __name__=='__main__':
    main()
