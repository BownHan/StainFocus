"""Pure scoring and atomic provenance helpers for the frozen model reference."""
import hashlib,json,math,os,tempfile
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=path.parent,delete=False,encoding='utf-8') as f:
        json.dump(value,f,indent=2,ensure_ascii=False,allow_nan=False);temp=f.name
    os.replace(temp,path)

def option_score(logit_a,logit_b,positive_letter):
    if positive_letter not in ('A','B'):raise ValueError('Invalid positive option')
    d=float(logit_b)-float(logit_a)
    if not math.isfinite(d):raise ValueError('Nonfinite logits')
    p_b=math.exp(-max(-d,0))/(math.exp(-max(-d,0))+math.exp(-max(d,0)))
    return p_b if positive_letter=='B' else 1-p_b

def ensemble(scores):
    if len(scores)!=2 or any(not math.isfinite(x) or not 0<=x<=1 for x in scores):
        raise ValueError('Require both counterbalanced scores')
    return sum(scores)/2

def valid_complete(path,expected):
    p=Path(path)
    if not p.exists():return False
    d=json.loads(p.read_text())
    return d.get('fits')==expected

def prediction_filename(case_id):
    return hashlib.sha256(str(case_id).encode("utf-8")).hexdigest()+".json"
