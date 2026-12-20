"""Preserve each native dataset output and augmentation random stream exactly."""
import random
import torch
from PIL import Image
from torchvision.transforms import functional as F

from data import NORMALIZE,Records,SegImages,augment,record_collate


class ClassStructureRecords(Records):
    def __getitem__(self,index):
        before=random.getstate()
        base=super().__getitem__(index)
        after=random.getstate()
        high=[];masks=[];phases=[]
        try:
            random.setstate(before)
            case=self.cases.iloc[index]
            for row in self.images[case.case_id].sort_values('phase_index').itertuples():
                with Image.open(row.cache_image_path) as f:image=f.convert('RGB')
                with Image.open(row.cache_mask_path) as f:mask=f.convert('L').resize(image.size,Image.Resampling.NEAREST)
                if self.train:image,mask=augment(image,mask,False)
                high.append(NORMALIZE(F.to_tensor(F.resize(image,[384,384]))))
                masks.append((F.to_tensor(F.resize(mask,[224,224],interpolation=F.InterpolationMode.NEAREST))>0).float())
                phases.append({'native':0,'acetic':1,'iodine':2}[row.phase])
        finally:random.setstate(after)
        return (*base,torch.stack(high),torch.stack(masks),torch.tensor(phases))


def class_structure_collate(rows):
    native=record_collate([row[:3] for row in rows])
    return (*native,torch.cat([r[3] for r in rows]),torch.cat([r[4] for r in rows]),torch.cat([r[5] for r in rows]))


class SegStructureImages(SegImages):
    def __getitem__(self,index):
        before=random.getstate();base=super().__getitem__(index);after=random.getstate()
        row=self.frame.iloc[index]
        opposite={'acetic':'iodine','iodine':'acetic'}.get(row.phase)
        candidates=self.frame[(self.frame.case_id==row.case_id)&(self.frame.phase==opposite)] if opposite else self.frame.iloc[:0]
        if len(candidates)>1:raise ValueError('Companion phase duplicates require a separate protocol')
        if not len(candidates):return (*base,torch.zeros_like(base[0]),False)
        try:
            random.setstate(before)
            with Image.open(candidates.iloc[0].cache_image_path) as f:image=f.convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
            if self.train:image,_=augment(image,None,False)
            companion=NORMALIZE(F.to_tensor(image))
        finally:random.setstate(after)
        return (*base,companion,True)
