"""Case-level images with synchronized geometry and no invented ROI or phase labels."""
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import functional as F
from data import NORMALIZE
from v5_data import geometry,transform
class Cases(Dataset):
 def __init__(self,cases,images,train=False):self.cases=cases.reset_index(drop=True);self.images=images;self.train=train
 def __len__(self):return len(self.cases)
 def __getitem__(self,i):
  c=self.cases.iloc[i];low=[];high=[];params=geometry() if self.train else None
  for row in self.images[self.images.case_id==c.case_id].sort_values('image_id').itertuples():
   with Image.open(row.image_path) as f:im=f.convert('RGB')
   if self.train:im,_=transform(im,None,params)
   low.append(NORMALIZE(F.to_tensor(F.resize(im,[224,224]))));high.append(NORMALIZE(F.to_tensor(F.resize(im,[384,384]))))
  return torch.stack(low),float(c.binary_label),c.case_id,torch.stack(high)
def collate(batch):
 x=torch.cat([b[0] for b in batch]);idx=torch.cat([torch.full((len(b[0]),),i,dtype=torch.long) for i,b in enumerate(batch)])
 return x,idx,torch.tensor([b[1] for b in batch]),[b[2] for b in batch],torch.cat([b[3] for b in batch])
