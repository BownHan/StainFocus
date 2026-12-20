"""Build provenance-preserving cases from ZIP paths, not the flattened old extraction."""
import zipfile,re,hashlib,io
from pathlib import Path
from collections import Counter
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from mcommon import WORK,P,save,sha
ZIP=Path(__file__).resolve().parents[2]/'01_data/malhari_original.zip'
def parse(n):
 m=re.fullmatch(r'Malhari Dataset/Malhari_Dataset_V1/colposcopic/(CIN[123])/P \((\d+)\)/([^/]+)',n)
 if not m:raise ValueError('Unrecognized ZIP member: '+n)
 grade,number,filename=m.groups()
 return grade,grade+'_P'+number.zfill(2),filename

def main():
 WORK.mkdir(exist_ok=True);rows=[];seen={};duplicates=[]
 with zipfile.ZipFile(ZIP) as z:
  assert len(z.namelist())==134
  for n in sorted(z.namelist()):
   grade,case,name=parse(n);raw=z.read(n)
   with Image.open(io.BytesIO(raw)) as f:
    im=f.convert('RGB');pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest();size=im.size
   if pixel in seen:
    old=seen[pixel];assert old['case_id']==case,'Cross-case duplicate requires review'
    duplicates.append({'removed':n,'retained':old['zip_member'],'case_id':case});continue
   dest=WORK/'images'/case/name;dest.parent.mkdir(parents=True,exist_ok=True)
   if dest.exists():assert dest.read_bytes()==raw
   else:dest.write_bytes(raw)
   row={'case_id':case,'identity_key':case,'grade':grade,'binary_label':int(grade!='CIN1'),
        'image_id':case+'_'+Path(name).stem,'image_path':str(dest),'cache_image_path':str(dest),
        'phase':'unknown','zip_member':n,'sha256':hashlib.sha256(raw).hexdigest(),'pixel_sha256':pixel,'width':size[0],'height':size[1]}
   rows.append(row);seen[pixel]=row
 images=pd.DataFrame(rows);cases=images[['case_id','identity_key','grade','binary_label']].drop_duplicates().sort_values('case_id').reset_index(drop=True)
 assert len(images)==132 and len(cases)==32 and len(duplicates)==2
 assert cases.grade.value_counts().to_dict()=={'CIN1':13,'CIN2':11,'CIN3':8}
 cases['fold']=-1
 for fold,(_,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=P['split_seed']).split(cases,cases.grade)):cases.loc[test,'fold']=fold
 for k in range(5):
  for fs in [[k],[(k+1)%5],[j for j in range(5) if j not in [k,(k+1)%5]]]:assert cases[cases.fold.isin(fs)].binary_label.nunique()==2
 for name,d in [('images',images),('cases',cases)]:
  path=WORK/(name+'.csv');s=d.to_csv(index=False)
  if path.exists():assert path.read_text()==s,'Manifest already exists with different content'
  else:path.write_text(s)
 save(WORK/'audit.json',{'zip_sha256':sha(ZIP),'original_images':134,'images':132,'cases':32,'duplicates':duplicates,
 'grade_cases':cases.grade.value_counts().to_dict(),'grade_images':images.grade.value_counts().to_dict(),
 'fold_cases':{str(k):v for k,v in cases.fold.value_counts().to_dict().items()},
 'identity':'Grade plus P number; P numbers repeat between grades. Treat distinct grade folders as distinct cases following supplied dataset structure; no independent patient registry.',
 'labels':'Directory CIN grade supplied by dataset; independent pathology metadata not present in ZIP.',
 'mask_available':False,'phase_available':False})
 print((WORK/'audit.json').read_text())
if __name__=='__main__':main()
