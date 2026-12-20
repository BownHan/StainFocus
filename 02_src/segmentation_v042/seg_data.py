"""Restricted data tensors. Preserve the exact PIL resize and original grouped splits."""
from pathlib import Path
import os, sys, hashlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ['OPENBLAS_NUM_THREADS']='1'
from concurrent.futures import ThreadPoolExecutor
import torch
import numpy as np
from PIL import Image
SRC=Path(__file__).resolve().parent
ROOT=SRC.parents[1]
for name in ['colpo_v2','strong_core_v4','review_matched_v1']:
    sys.path.insert(0,str(ROOT/'02_src'/name))
from runtime import data, setup, save, partition
OUT=ROOT/'05_runs/segmentation_v042'
OUT.mkdir(exist_ok=True)
CACHE=OUT/'inputs_restricted.pt'
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def source():
    return [digest(ROOT/'01_data/manifests'/p) for p in ['cases.csv','images.csv']]
def load_image(r):
    with Image.open(r.cache_image_path) as f:
        x=np.array(f.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
    with Image.open(r.cache_mask_path) as f:
        y=np.array(f.convert('L').resize((224,224),Image.Resampling.NEAREST))>0
    return x,y
def generate():
    frame,cases=data()
    assert not frame.duplicated(['case_id','phase']).any()
    for fold in range(5): partition(cases,fold)
    with ThreadPoolExecutor(10) as pool:
        x,y=zip(*pool.map(load_image,frame.itertuples()))
    payload=dict(x=torch.tensor(np.stack(x)),y=torch.tensor(np.stack(y)),source=source())
    assert payload['y'].flatten(1).any(1).all()
    tmp=CACHE.with_suffix('.tmp')
    torch.save(payload,tmp)
    tmp.replace(CACHE)
    print('cached',len(frame),flush=True)
if __name__=='__main__':
    generate()

import json
from v4_dual import StrongSegmenter
from torch.nn import functional as F
OLD=ROOT/'05_runs/review_matched_v1/fits/segmentation'
def model_for(fold,seed,arm='full'):
    path=OLD/arm/f'seed{seed}/fold{fold}'
    meta=json.loads((path/'train_metrics.json').read_text())
    assert (meta['fold'],meta['seed'],meta['variant'])==(fold,seed,arm)
    assert digest(path/'model.pt')==meta['checkpoint_sha256']
    net=StrongSegmenter()
    net.load_state_dict(torch.load(path/'model.pt',weights_only=True,map_location='cpu'))
    return net.eval().to('cuda',memory_format=torch.channels_last)
class Split:
    def __init__(self,fold,part):
        frame,cases=data()
        cases=partition(cases,fold)[['train','val','outer'].index(part)]
        frame=frame[frame.case_id.isin(cases.case_id)]
        cached=torch.load(CACHE,weights_only=True,map_location='cpu')
        assert source()==cached['source']
        idx=frame.index.to_numpy()
        self.frame=frame.reset_index(drop=True)
        self.x=cached['x'][idx].cuda().float()/255.
        self.x=((self.x-self.x.new_tensor([.485,.456,.406]))/self.x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
        self.y=cached['y'][idx,None].cuda().float()
        pairs={(r.case_id,r.phase):i for i,r in enumerate(self.frame.itertuples())}
        self.other=torch.tensor([pairs.get((r.case_id,dict(acetic='iodine',iodine='acetic').get(r.phase)),-1) for r in self.frame.itertuples()],device='cuda')
        self.ok=self.other>=0
        self.c=self.x[self.other]*self.ok[:,None,None,None]
        self.phase=torch.tensor(self.frame.phase.map({'native':0,'acetic':1,'iodine':2}).to_numpy(),device='cuda')
def metric(p,y):
    axes=(1,2,3)
    tp=(p*y).sum(axes)
    s=p.sum(axes)+y.sum(axes)
    return torch.stack([2*tp/s,tp/(s-tp)],1)
@torch.inference_mode()
def predict(net,d,views=((224,False,False),),enabled=True):
    results=[]
    for size,h,v in views:
        flip=[i for i,b in [(2,v),(3,h)] if b]
        def scale(x):
            if size!=224:x=F.interpolate(x,size=(size,size),mode='bilinear',align_corners=False)
            return x.flip(flip).contiguous(memory_format=torch.channels_last)
        values=[]
        for part in torch.arange(len(d.x),device='cuda').split(16):
            with torch.autocast('cuda'):
                z=net(scale(d.x[part]),enabled=enabled,companion_images=scale(d.c[part]),has_companion=d.ok[part])['mask_logits']
            z=z.float().flip(flip)
            if size!=224:z=F.interpolate(z,(224,224),mode='bilinear',align_corners=False)
            values.append(z)
        results.append(torch.cat(values))
    return torch.stack(results)

