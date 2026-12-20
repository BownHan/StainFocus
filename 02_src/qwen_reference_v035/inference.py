"""Zero-shot Qwen reference using the original counterbalanced Huatuo prompt."""
import base64
import csv
import fcntl
import getpass
import hashlib
import io
import json
import math
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
WORK = ROOT / "11_qwen_reference_v035"
PROMPT = json.loads((HERE.parent / "foundation_reference_v1/protocol.json").read_text())
MODEL = "qwen4-35b-a3b"
PHASES = ("native", "acetic", "iodine", "unknown")
ORDER = ("Malhari", "Private")
SOURCES = {"Malhari":ROOT/"10_malhari", "Private":ROOT/"01_data/manifests"}
TOTALS = {"Malhari":(32,132), "Private":(580,1044)}
PARAMS = dict(model=MODEL, temperature=0, max_tokens=8, stream=False,
              enable_thinking=False, logprobs=True, top_logprobs=5)
LOCAL = threading.local()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(p, obj):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2,allow_nan=False))
    tmp.replace(p)


def cohort(name):
    groups = {}
    with (SOURCES[name]/"images.csv").open() as f:
        for row in csv.DictReader(f):
            phase = row["phase"]
            assert phase in PHASES
            groups.setdefault(row["case_id"],[]).append(
                (PHASES.index(phase),row["image_id"],Path(row["cache_image_path"])))
    assert (len(groups),sum(map(len,groups.values())))==TOTALS[name]
    return {cid:sorted(rows) for cid,rows in groups.items()}


def encode(image, name):
    # Use only fresh RGB pixels. Exclude the device overlay band before encoding.
    if name == "Private":
        if image.size != (384,256):
            raise ValueError("unexpected cached dimensions")
        image = image.crop((0,36,384,256))
    frame = Image.new("RGB",image.size)
    frame.paste(image.convert("RGB"))
    ratio = min(1,math.sqrt(200704/(frame.width*frame.height)))
    if ratio < 1:
        frame = frame.resize((int(frame.width*ratio),int(frame.height*ratio)),Image.Resampling.LANCZOS)
    b = io.BytesIO()
    frame.save(b,format="JPEG",quality=95,subsampling=0)
    return b.getvalue()


def content(name,rows):
    items = []
    for phase,_,path in rows:
        with Image.open(path) as img:
            b = encode(img,name)
        items += [dict(type="text",text="Image phase: "+PHASES[phase]+"."),
                  dict(type="image_url",image_url={"url":"data:image/jpeg;base64,"+base64.b64encode(b).decode()})]
    return items


def parse(result, positive):
    assert result["model"] == MODEL
    c = result["choices"][0]
    if c.get("finish_reason") not in ("stop","length"):
        raise ValueError("incomplete")
    ans = c["message"]["content"].strip()
    if ans not in ("A","B"):
        raise ValueError("unexpected answer format")
    log = next(row for row in c["logprobs"]["content"] if row["token"].strip())
    if log["token"].strip()!=ans:
        raise ValueError("invalid first answer token")
    masses = {"A":0., "B":0.}
    for candidate in log["top_logprobs"]:
        token = candidate["token"].strip()
        if token in masses:
            masses[token] += math.exp(float(candidate["logprob"]))
    total = sum(masses.values())
    if not (0 < total <= 1.00001 and masses[ans]>0):
        raise ValueError("invalid candidate mass")
    usage = result["usage"]
    visual = int(usage["prompt_tokens_details"]["image_tokens"])
    if visual<=0:
        raise ValueError("missing image tokens")
    return dict(score=masses[positive]/total, mass=total, both=min(masses.values())>0,
                image_tokens=visual, input_tokens=usage["prompt_tokens"],
                output_tokens=usage["completion_tokens"],positive_answer=ans==positive,
                a=masses["A"],b=masses["B"])


def request(endpoint,key,items,order):
    if not hasattr(LOCAL,"session"):
        LOCAL.session=requests.Session()
        LOCAL.session.trust_env=False
    question = PROMPT["prompt"].format(options=PROMPT["options"][order])
    payload = dict(**PARAMS,messages=[dict(role="user",content=items+[dict(type="text",text=question)])])
    for attempt in range(6):
        try:
            res = LOCAL.session.post(endpoint+"/chat/completions",json=payload,
                    headers={"Authorization":"Bearer "+key},timeout=(10,60),allow_redirects=False)
        except requests.RequestException:
            status = 0
        else:
            status = res.status_code
            if status==200:
                return parse(res.json(),PROMPT["positive_letters"][order])
            if status==400 and res.json().get("error",{}).get("code")=="data_inspection_failed":
                return {"unavailable":"data_inspection_failed"}
            if status not in (429,408,500,502,503,504):
                raise RuntimeError("API status %d"%status)
        time.sleep(min(30,2**attempt)+random.random())
    raise RuntimeError("API retries exhausted, status %d"%status)


def freeze():
    config=dict(model=MODEL,params=PARAMS,source=sha(Path(__file__).read_bytes()),
         protocol=sha(json.dumps(PROMPT,sort_keys=True).encode()),
         data={k:[sha((v/p).read_bytes()) for p in ("cases.csv","images.csv")] for k,v in SOURCES.items()})
    frozen = WORK/"protocol.json"
    if frozen.exists():
        assert json.loads(frozen.read_text())==config
    else:
        save(frozen,config)
    return sha(frozen.read_bytes())


def file_for(name,cid,order):
    return WORK/name/(sha(cid.encode())+f"_{order}.json")


def process(endpoint,key,name,cid,rows,digest):
    items=content(name,rows)
    uid=sha(json.dumps(items).encode())
    for order in range(2):
        p=file_for(name,cid,order)
        if p.exists():
            record=json.loads(p.read_text())
            assert record["release"]==digest and record["pixels"]==uid
        else:
            record=request(endpoint,key,items,order)
            record.update(pixels=uid,release=digest,order=order,n_images=len(rows))
            save(p,record)
        if "unavailable" in record:
            break


def run(endpoint,key):
    start=time.time()
    digest=freeze()
    for name in ORDER:
        items=sorted(cohort(name).items())
        process(endpoint,key,name,*items[0],digest)
        n=1
        fails={}
        with ThreadPoolExecutor(max_workers=8) as pool:
            tasks=[pool.submit(process,endpoint,key,name,cid,rows,digest) for cid,rows in items[1:]]
            for fut in as_completed(tasks):
                err = fut.exception()
                if err:
                    reason = str(err) if type(err) in (ValueError,RuntimeError) else type(err).__name__
                    fails[reason]=fails.get(reason,0)+1
                    if sum(fails.values())>=6:
                        for t in tasks:
                            t.cancel()
                        raise RuntimeError("repeated failures "+str(fails))
                else:
                    n+=1
                if n%10==0 or n==len(items) or err:
                    progress=dict(dataset=name,complete=n,total=len(items),elapsed=round(time.time()-start),errors=fails)
                    save(WORK/"progress.json",progress)
                    print(progress,flush=True)
        if fails:
            raise RuntimeError("unresolved requests "+str(fails))
    save(WORK/"inference_done.json",dict(release=digest,exams=612,
         passes=sum(len(list((WORK/name).glob("*.json"))) for name in ORDER)))


if __name__=="__main__":
    os.umask(0o077)
    WORK.mkdir(exist_ok=True)
    endpoint=os.environ["DASHSCOPE_BASE_URL"].rstrip("/")
    assert re.fullmatch(r"https://[a-z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com/compatible-mode/v1",endpoint)
    with (WORK/"inference.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(endpoint,os.getenv("DASHSCOPE_API_KEY") or getpass.getpass("API key: "))
