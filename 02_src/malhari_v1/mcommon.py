import hashlib,json,os,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];SOURCE=Path(__file__).resolve().parent
WORK=ROOT/'10_malhari';P=json.loads((SOURCE/'protocol.json').read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def save(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.NamedTemporaryFile('w',dir=p.parent,delete=False) as f:json.dump(v,f,indent=2,allow_nan=False);n=f.name
 os.replace(n,p)
def freeze():
 files={str(p):sha(p) for p in SOURCE.iterdir() if p.suffix in ['.py','.json']}
 for n in ['cases.csv','images.csv','audit.json']:files[str(WORK/n)]=sha(WORK/n)
 for folder in ['colpo_v2','strong_core_v4','structural_followup_v5','review_matched_v1','deadline_baselines_v2','foundation_reference_v1']:
  for p in (ROOT/'02_src'/folder).glob('*.py'):files[str(p)]=sha(p)
 p=WORK/'release.json'
 if p.exists():assert json.loads(p.read_text())==files,'Frozen inputs changed'
 else:save(p,files)
 return sha(p)
def source_checkpoint(model,fold,seed):
 if model in ['resnet18','proposed']:
  variant='core' if model=='resnet18' else 'full'
  return ROOT/f'05_runs/review_matched_v1/fits/classification/{variant}/seed{seed}/fold{fold}/model.pt'
 return ROOT/f'05_runs/deadline_baselines_v2/fits/classification/{model}/seed{seed}/fold{fold}/model.pt'
