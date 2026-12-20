"""Reuse the frozen Private model/prompt without changing its files or results."""
import sys,importlib.util,json
from mcommon import ROOT,WORK,SOURCE,save,sha,freeze
sys.path.insert(0,str(ROOT/'02_src/foundation_reference_v1'))
spec=importlib.util.spec_from_file_location('malhari_foundation',ROOT/'02_src/foundation_reference_v1/run.py')
f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
import pandas as pd
from malhari_metrics import describe

def main():
 digest=freeze();original=ROOT/'09_foundation_reference'
 assert (original/'COMPLETE.json').exists(),'Private foundation reference must finish first'
 out=WORK/'foundation';out.mkdir(exist_ok=True);link=out/'model'
 if not link.exists():link.symlink_to(original/'model',target_is_directory=True)
 f.WORK=out
 processor,model,ids=f.load_model();images=pd.read_csv(WORK/'images.csv');records=[]
 for cid,g in images.groupby('case_id',sort=True):
  dest=out/'predictions'/f'{cid}.json'
  if dest.exists():
   result=json.loads(dest.read_text());assert result['release_sha256']==digest
  else:
   result=f.score_exam(processor,model,ids,g.sort_values('image_id')[['cache_image_path','phase']].to_dict('records'))
   result.update(case_id=cid,release_sha256=digest);save(dest,result)
  records.append(result);save(WORK/'STATUS.json',{'stage':'medical_foundation_classification','completed':len(records),'total':32})
 cases=pd.read_csv(WORK/'cases.csv');d=pd.DataFrame([{'id':r['case_id'],'probability':r['score'],'seed':0} for r in records])
 d=d.merge(cases[['case_id','binary_label']],left_on='id',right_on='case_id',validate='one_to_one').rename(columns={'binary_label':'label'})
 report={'experiment':'Frozen medical vision-language model; no Malhari training','model':f.P['model_id'],'model_revision':f.P['revision'],
 'protocol':f.P,'results':describe(d),'mean_option_order_difference':sum(abs(r['counterbalanced_scores'][0]-r['counterbalanced_scores'][1]) for r in records)/len(records),
 'mean_option_probability_mass':sum(q['option_probability_mass'] for r in records for q in r['diagnostics'])/(2*len(records)),
 'release_sha256':digest}
 save(WORK/'foundation_summary.json',report);save(WORK/'FOUNDATION_COMPLETE.json',{'cases':32,'summary_sha256':sha(WORK/'foundation_summary.json')})
if __name__=='__main__':main()
