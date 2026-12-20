"""Only the predeclared geometric augmentations; no new inference modules."""
import v5_env
import random
import torch
from PIL import Image
from torchvision.transforms import functional as F
from data import NORMALIZE
from v4_data import ClassStructureRecords,SegStructureImages


def geometry(angle=10,shift=.03,scale=(.95,1.05)):
 return (random.random()<.5,random.uniform(-angle,angle),random.uniform(-shift,shift),random.uniform(-shift,shift),random.uniform(*scale))


def transform(image,mask,parameters,*,photometric=True):
 flip,theta,dx,dy,scale=parameters
 if flip:
  image=F.hflip(image)
  if mask is not None:mask=F.hflip(mask)
 translation=[round(dx*image.width),round(dy*image.height)]
 image=F.affine(image,theta,translation,scale,[0.,0.],interpolation=F.InterpolationMode.BILINEAR,fill=[124,116,104])
 if mask is not None:mask=F.affine(mask,theta,translation,scale,[0.,0.],interpolation=F.InterpolationMode.NEAREST,fill=0)
 if photometric:
  image=F.adjust_brightness(image,random.uniform(.92,1.08));image=F.adjust_contrast(image,random.uniform(.92,1.08))
 return image,mask


class SynchronizedClassRecords(ClassStructureRecords):
 def __getitem__(self,index):
  if not self.train:return super().__getitem__(index)
  case=self.cases.iloc[index];parameters=geometry();low=[];high=[];masks=[];phases=[]
  for row in self.images[case.case_id].sort_values('phase_index').itertuples():
   with Image.open(row.cache_image_path) as f:image=f.convert('RGB')
   with Image.open(row.cache_mask_path) as f:mask=f.convert('L').resize(image.size,Image.Resampling.NEAREST)
   image,mask=transform(image,mask,parameters)
   low.append(NORMALIZE(F.to_tensor(F.resize(image,[224,224]))));high.append(NORMALIZE(F.to_tensor(F.resize(image,[384,384]))))
   masks.append((F.to_tensor(F.resize(mask,[224,224],interpolation=F.InterpolationMode.NEAREST))>0).float());phases.append({'native':0,'acetic':1,'iodine':2}[row.phase])
  return torch.stack(low),float(case.binary_label),case.case_id,torch.stack(high),torch.stack(masks),torch.tensor(phases)


class StrongerGeometrySegImages(SegStructureImages):
 def __getitem__(self,index):
  if not self.train:return super().__getitem__(index)
  row=self.frame.iloc[index]
  with Image.open(row.cache_image_path) as f:image=f.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
  with Image.open(row.cache_mask_path) as f:mask=f.convert('L').resize((224,224),Image.Resampling.NEAREST)
  parameters=geometry(20,.05,(.9,1.1));image,mask=transform(image,mask,parameters)
  x=NORMALIZE(F.to_tensor(image));target=(F.to_tensor(mask)>0).float()
  opposite={'acetic':'iodine','iodine':'acetic'}.get(row.phase)
  candidates=self.frame[(self.frame.case_id==row.case_id)&(self.frame.phase==opposite)] if opposite else self.frame.iloc[:0]
  if len(candidates)>1:raise ValueError('Duplicate companion phase')
  if not len(candidates):return x,target,index,torch.zeros_like(x),False
  with Image.open(candidates.iloc[0].cache_image_path) as f:comp=f.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
  comp,_=transform(comp,None,parameters)
  return x,target,index,NORMALIZE(F.to_tensor(comp)),True
