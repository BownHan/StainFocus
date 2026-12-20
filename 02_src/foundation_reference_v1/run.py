"""Read-only, label-blind model inference followed by descriptive cohort evaluation."""
import argparse,json,os,time
from pathlib import Path
from common import sha,save,option_score,ensemble,prediction_filename
ROOT=Path(__file__).resolve().parents[2]
WORK=ROOT/'09_foundation_reference'
SOURCE=Path(__file__).resolve().parent
P=json.loads((SOURCE/'protocol.json').read_text())

def freeze():
    files={str(p):sha(p) for p in sorted(SOURCE.glob('*')) if p.suffix in ('.py','.json')}
    ready=WORK/'MODEL_READY.json'
    assert json.loads(ready.read_text())['revision']==P['revision']
    files[str(ready)]=sha(ready)
    for n in ['cases.csv','images.csv']:
        p=ROOT/'01_data/manifests'/n;files[str(p)]=sha(p)
    path=WORK/'release.json'
    if path.exists():assert json.loads(path.read_text())==files,'Frozen inputs changed'
    else:save(path,files)
    return sha(path)

def load_model():
    import torch
    from transformers import AutoProcessor,AutoModelForImageTextToText,BitsAndBytesConfig
    torch.set_num_threads(2)
    model_path=WORK/'model'
    processor=AutoProcessor.from_pretrained(model_path,local_files_only=True,
            min_pixels=P['min_pixels'],max_pixels=P['max_pixels'])
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForImageTextToText.from_pretrained(model_path,local_files_only=True,
            quantization_config=q,dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='sdpa').eval()
    option_ids={}
    for letter in ('A','B'):
        ids=processor.tokenizer.encode(letter,add_special_tokens=False)
        assert len(ids)==1,f'Option {letter} is not one token'
        option_ids[letter]=ids[0]
    save(WORK/'runtime.json',{'model_class':type(model).__name__,'processor_class':type(processor).__name__,
        'option_token_ids':option_ids,'torch':torch.__version__,
        'transformers':__import__('transformers').__version__,'cuda':torch.version.cuda,
        'quantization':q.to_dict(),'revision':P['revision']})
    return processor,model,option_ids

def score_exam(processor,model,ids,rows):
    import torch
    from PIL import Image
    scores=[];diagnostics=[];tiles=[]
    # Paths and ground-truth labels are never included in the model prompt.
    for r in rows:
        with Image.open(r['cache_image_path']) as im:tiles.append(im.convert('RGB').copy())
    for options,positive in zip(P['options'],P['positive_letters']):
        content=[]
        for r,im in zip(rows,tiles):
            content.extend([{'type':'text','text':f"Image phase: {r['phase']}."},{'type':'image','image':im}])
        content.append({'type':'text','text':P['prompt'].format(options=options)})
        inputs=processor.apply_chat_template([{'role':'user','content':content}],tokenize=True,
                add_generation_prompt=True,enable_thinking=False,return_dict=True,return_tensors='pt').to(model.device)
        with torch.inference_mode():
            out=model(**inputs,use_cache=False,logits_to_keep=1)
            logits=out.logits[0,-1].float()
            a=float(logits[ids['A']]);b=float(logits[ids['B']])
            total=torch.logsumexp(logits,dim=-1)
            mass=float(torch.exp(logits[[ids['A'],ids['B']]]-total).sum())
            top=int(logits.argmax())
        scores.append(option_score(a,b,positive))
        diagnostics.append({'logit_A':a,'logit_B':b,'option_probability_mass':mass,
            'top_token_id':top,'top_token_is_option':top in ids.values(),'input_tokens':inputs.input_ids.shape[-1]})
        del inputs,out,logits
    return {'score':ensemble(scores),'counterbalanced_scores':scores,'diagnostics':diagnostics}

def evaluate(records,digest):
    import numpy as np,pandas as pd
    from sklearn.metrics import roc_auc_score,average_precision_score,confusion_matrix,balanced_accuracy_score
    cases=pd.read_csv(ROOT/'01_data/manifests/cases.csv')
    pred=pd.DataFrame([{'case_id':r['case_id'],'score':r['score']} for r in records])
    d=cases.merge(pred,on='case_id',validate='one_to_one');assert len(d)==580
    y=d.binary_label.to_numpy();s=d.score.to_numpy();groups=d.identity_key.to_numpy()
    tn,fp,fn,tp=confusion_matrix(y,s>=.5,labels=[0,1]).ravel()
    values={'AUROC':float(roc_auc_score(y,s)),'AUPRC':float(average_precision_score(y,s)),
        'sensitivity_at_0.5':float(tp/(tp+fn)),'specificity_at_0.5':float(tn/(tn+fp)),
        'balanced_accuracy_at_0.5':float(balanced_accuracy_score(y,s>=.5))}
    rng=np.random.default_rng(P['bootstrap_seed']);unique=np.unique(groups)
    idx=[np.flatnonzero(groups==g) for g in unique];boots=[]
    for _ in range(P['bootstrap_repeats']):
        take=np.concatenate([idx[i] for i in rng.integers(len(idx),size=len(idx))])
        if len(np.unique(y[take]))<2:continue
        boots.append([roc_auc_score(y[take],s[take]),average_precision_score(y[take],s[take])])
    intervals=np.quantile(boots,[.025,.975],axis=0)
    diag=[q for r in records for q in r['diagnostics']]
    report={'model':P['model_id'],'revision':P['revision'],'protocol':P,
        'n_examinations':len(d),'n_groups':len(unique),'n_positive':int(y.sum()),'metrics':values,
        'CI95':{n:intervals[:,i].tolist() for i,n in enumerate(['AUROC','AUPRC'])},
        'confusion_at_0.5':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},
        'mean_option_probability_mass':float(np.mean([q['option_probability_mass'] for q in diag])),
        'top_token_not_option_fraction':float(np.mean([not q['top_token_is_option'] for q in diag])),
        'mean_absolute_option_order_difference':float(np.mean([abs(r['counterbalanced_scores'][0]-r['counterbalanced_scores'][1]) for r in records])),
        'interpretation':'Descriptive frozen zero-shot reference with NF4 quantization and thinking disabled. Not a model ranking, matched-training comparison, clinical ceiling, or calibrated disease probability.',
        'release_sha256':digest,'bootstrap_valid':len(boots)}
    save(WORK/'summary.json',report)
    export=ROOT/'06_reports/export/foundation_reference_v1';save(export/'summary.json',report)
    save(WORK/'COMPLETE.json',{'examinations':len(d),'summary_sha256':sha(WORK/'summary.json'),'release_sha256':digest})

def main():
    import pandas as pd
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    digest=freeze();processor,model,ids=load_model()
    if args.smoke:
        # Synthetic image avoids exposing clinical outcomes during setup.
        from PIL import Image
        p=WORK/'synthetic_smoke.png';Image.new('RGB',(384,256),(130,90,90)).save(p)
        result=score_exam(processor,model,ids,[{'cache_image_path':str(p),'phase':'acetic'}])
        save(WORK/'SMOKE_PASSED.json',{'release_sha256':digest,'finite_score':0<=result['score']<=1,
            'image':'synthetic','inference_test':result});return
    assert json.loads((WORK/'SMOKE_PASSED.json').read_text())['release_sha256']==digest
    images=pd.read_csv(ROOT/'01_data/manifests/images.csv',usecols=['case_id','image_id','phase','cache_image_path'])
    images['order']=images.phase.map({'native':0,'raw':0,'acetic':1,'acetic_acid':1,'iodine':2}).fillna(3)
    rows=images.sort_values(['case_id','order','image_id']).to_dict('records')
    from itertools import groupby
    records=[];start=time.time()
    for case_id,group in groupby(rows,key=lambda r:r['case_id']):
        group=list(group);out=WORK/'predictions_restricted'/prediction_filename(case_id)
        # IDs are used only for on-server linkage, never in prompts.
        image_hashes={r['image_id']:sha(r['cache_image_path']) for r in group}
        if out.exists():
            result=json.loads(out.read_text());assert result['release_sha256']==digest and result['image_hashes']==image_hashes
        else:
            result=score_exam(processor,model,ids,group)
            result.update(case_id=case_id,release_sha256=digest,image_hashes=image_hashes)
            save(out,result)
        records.append(result)
        save(WORK/'STATUS.json',{'stage':'inference','completed':len(records),'total':580,'elapsed_seconds':time.time()-start})
    assert len(records)==580
    evaluate(records,digest)
if __name__=='__main__':main()
