"""EXP-2. Isolated GPU inference benchmark: same two-phase examination,100 trials."""
from pathlib import Path
import sys,json,time,gc,os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
R=Path(__file__).resolve().parents[2];O=R/'06_reports/export/word_revision_v031';O.mkdir(exist_ok=True,parents=True)
import torch,numpy as np
PROFILE_FP32=False

def measure(fn,model,profile=True):
 global PROFILE_FP32
 with torch.inference_mode():
  for _ in range(10):fn()
  torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();times=[]
  for _ in range(100):
   torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
  peak=torch.cuda.max_memory_allocated()/1e9
  flops=None
  if profile:
   PROFILE_FP32=True
   with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True) as p:fn()
   flops=sum(x.flops for x in p.key_averages())/1e9
   PROFILE_FP32=False
 return {'params_M':sum(p.numel() for p in model.parameters())/1e6,'supported_ops_GFLOPs':flops,'peak_allocated_GB':peak,'mean_ms_exam':float(np.mean(times)),'sd_ms':float(np.std(times,ddof=1)),'warmup':10,'repeats':100}

from refine import Refine,OUT, F
import timm
sys.path.insert(0,str(R/'02_src/review_matched_v1'))
import run as e
e.setup(2026);images,cases=e.data();pairs=images.groupby('case_id').phase.agg(lambda x:{'acetic','iodine'}.issubset(set(x)));case=sorted(pairs[pairs].index)[0];frame=images[(images.case_id==case)&images.phase.isin(['acetic','iodine'])].sort_values('phase_index');ds=e.ClassStructureRecords(cases[cases.case_id==case],frame,False);batch=e.class_structure_collate([ds[0]]);x,records,y=batch[:3];x=x.cuda();records=records.cuda();high=batch[4].cuda();phases=batch[6].cuda();companion=x.flip(0);present=torch.ones(2,dtype=torch.bool,device='cuda');results={}
from features import image
def trained(net, path):
    net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return net.cuda().eval()
def transformer(size,weights):
    net=timm.create_model(f'vit_{size}_patch14_dinov2',pretrained=False,num_classes=0,dynamic_img_size=True)
    params=torch.load(OUT/weights,map_location='cpu',weights_only=True)
    params.pop('mask_token',None)
    net.load_state_dict(params)
    return net.eval().cuda()
clf=trained(e.StrongClassifier(),R/'05_runs/review_matched_v1/fits/classification/full/seed2026/fold0/model.pt')
seg=trained(e.StrongSegmenter(),OUT/'adapt/full_2026_0.pt').to(memory_format=torch.channels_last)
heads=[trained(Refine(c),OUT/f'refit/{n}_2026_0.pt').to(memory_format=torch.channels_last) for c,n in [(2304,'head'),(2048,'large')]]
nets=[transformer('base','verified.pth'),transformer('large','large.pth')]
bundle=torch.nn.ModuleList([clf,seg,*heads,*nets])
source=torch.tensor(np.stack([image(row) for row in frame.itertuples()]),device='cuda').float()/255
source=((source-source.new_tensor([.485,.456,.406]))/source.new_tensor([.229,.224,.225])).permute(0,3,1,2)
inputs=F.interpolate(source,(448,448),mode='bicubic',align_corners=False)
rgb=F.interpolate(x,(64,64),mode='bilinear',align_corners=False)
del source
def fn():
    with torch.autocast('cuda',enabled=not PROFILE_FP32):
        pr=clf(x,records,1,enabled=True,highres=high,phases=phases)
    maps=[]
    for flip in ([],[3],[2],[2,3]):
        z=x.flip(flip).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',enabled=not PROFILE_FP32):
            m=seg(z,enabled=True,companion_images=z.flip(0),has_companion=present)['mask_logits']
        scores=[m.float().flip(flip).sigmoid()]
        for net,head,layers,h in zip(nets,heads,([5,9,11],[11,20]),(768,1024)):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not PROFILE_FP32):
                feats=net.forward_intermediates(inputs.flip(flip),indices=layers,norm=False,intermediates_only=True)
            features=torch.cat([F.layer_norm(t.permute(0,2,3,1).float(),(h,)) for t in feats],-1)
            features=features.mul_(24).clamp_(-127,127).round_().to(torch.int8).permute(0,3,1,2).to(torch.float32 if PROFILE_FP32 else torch.bfloat16)/24
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=not PROFILE_FP32):
                mask=head(features,rgb.flip(flip))
            scores.append(mask.float().flip(flip).sigmoid())
        maps.append(.5*scores[0]+.25*(scores[1]+scores[2]))
    return pr,torch.stack(maps).mean(0)
with torch.inference_mode():
    check=fn()[1]
    assert check.shape==(2,1,224,224) and torch.isfinite(check).all()
    del check
result=measure(fn,bundle)
print(result)
Path('cost.json').write_text(json.dumps(result,indent=2))
