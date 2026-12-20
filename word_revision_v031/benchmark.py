"""EXP-2. Isolated GPU inference benchmark: same two-phase examination,100 trials."""
from pathlib import Path
import sys,json,time,gc,os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
R=Path(__file__).resolve().parents[1];O=R/'06_reports/export/word_revision_v031';O.mkdir(exist_ok=True,parents=True)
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

if '--vlm' in sys.argv:
 sys.path.insert(0,str(R/'02_src/foundation_reference_v1'));import run as vlm
 import pandas as pd
 from PIL import Image
 processor,model,ids=vlm.load_model();images=pd.read_csv(R/'01_data/manifests/images.csv');pairs=images.groupby('case_id').phase.agg(lambda x: {'acetic','iodine'}.issubset(set(x)));case=sorted(pairs[pairs].index)[0];rows=images[(images.case_id==case)&images.phase.isin(['acetic','iodine'])].sort_values('phase_index');inputs=[]
 for options in vlm.P['options']:
  content=[]
  for r in rows.itertuples():content.extend([{'type':'text','text':f'Image phase: {r.phase}.'},{'type':'image','image':Image.open(r.cache_image_path).convert('RGB')}])
  content.append({'type':'text','text':vlm.P['prompt'].format(options=options)})
  inputs.append(processor.apply_chat_template([{'role':'user','content':content}],tokenize=True,add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device))
 def fn():
  for x in inputs:model(**x,use_cache=False,logits_to_keep=1)
 result=measure(fn,model,False);result['params_M']=model.num_parameters()/1e6;result['precision']='NF4 fourbit, BF16 compute';result['passes_per_exam']=2;result['input_tokens']=[x.input_ids.shape[-1] for x in inputs];(O/'efficiency_vlm.json').write_text(json.dumps(result,indent=2))
else:
 sys.path.insert(0,str(R/'02_src/review_matched_v1'));import run as e
 sys.path.insert(0,str(R/'02_src/deadline_baselines_v2'));from models import Independent
 e.setup(2026);images,cases=e.data();pairs=images.groupby('case_id').phase.agg(lambda x:{'acetic','iodine'}.issubset(set(x)));case=sorted(pairs[pairs].index)[0];frame=images[(images.case_id==case)&images.phase.isin(['acetic','iodine'])].sort_values('phase_index');ds=e.ClassStructureRecords(cases[cases.case_id==case],frame,False);batch=e.class_structure_collate([ds[0]]);x,records,y=batch[:3];x=x.cuda();records=records.cuda();high=batch[4].cuda();phases=batch[6].cuda();companion=x.flip(0);present=torch.ones(2,dtype=torch.bool,device='cuda');results={}
 for name in ['resnet18','resnet50','densenet121','kim2022_roi_channel_r50_adapt','StainFocus','StainFocus_dual']:
  if name.startswith('StainFocus'):
   model=e.StrongClassifier().cuda().eval();model.load_state_dict(torch.load(R/'05_runs/review_matched_v1/fits/classification/full/seed2026/fold0/model.pt',map_location='cpu',weights_only=True));seg=None
   if name.endswith('dual'):
    seg=e.StrongSegmenter().cuda().eval();seg.load_state_dict(torch.load(R/'05_runs/review_matched_v1/fits/segmentation/full/seed2026/fold0/model.pt',map_location='cpu',weights_only=True));bundle=torch.nn.ModuleList([model,seg])
   else:bundle=model
   def fn():
    with torch.autocast('cuda',enabled=not PROFILE_FP32):
     model(x,records,1,enabled=True,highres=high,phases=phases)
     if seg is not None:seg(x,enabled=True,companion_images=companion,has_companion=present)
  else:
   model=Independent('classification',name).cuda().eval();bundle=model
   path=R/f'05_runs/deadline_baselines_v2/fits/classification/{name}/seed2026/fold0/model.pt'
   if name=='resnet18':
    state=torch.load(R/'05_runs/review_matched_v1/fits/classification/core/seed2026/fold0/model.pt',map_location='cpu',weights_only=True);model.core.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('core.')})
   else:model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
   def fn():
    with torch.autocast('cuda',enabled=not PROFILE_FP32):model(x,records,1)
  results[name]=measure(fn,bundle);del fn,bundle,model
  if name.startswith('StainFocus'):del seg
  gc.collect();torch.cuda.empty_cache();(O/'efficiency_cnn.json').write_text(json.dumps(results,indent=2))
 (O/'efficiency_protocol.json').write_text(json.dumps({'GPU':torch.cuda.get_device_name(),'batch':'one examination, two stained images','CNN_precision':'FP16 autocast','timing':'synchronized wall-clock forward only; excludes disk I/O and preprocessing; VLM includes two option-order forward passes','FLOPs':'torch.profiler supported convolution/matmul operators, multiply+add=2; incomplete operation coverage, not full theoretical FLOPs','VRAM':'peak torch allocated bytes including resident model and prepared tensors, decimal GB','selection':'lexically first available two-phase examination; independent of pathology and predictions'},indent=2))
