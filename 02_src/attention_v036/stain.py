"""Exploratory stain-specific contrast descriptors computed on a 7x7 grid."""
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from correspondence import match,normalized


def color_map(img):
    # Same normalized coordinates as the 224-square heatmap. Omit top overlay.
    r,g,b=img.unbind(1)
    maximum=img.amax(1)
    minimum=img.amin(1)
    average=img.mean(1)
    valid=(maximum>.17)&(maximum<.97)
    valid[:,:36,:]=False
    saturation=(maximum-minimum)/(maximum+.01)
    light=(g+b)/2
    yellow=(g-b)/(g+b+.05)
    avg=F.avg_pool2d(average[:,None],5,1,2).squeeze(1)
    texture=(average-avg).abs()
    channels=torch.stack([light,saturation,yellow,texture],dim=1)
    mask=valid.float()[:,None]
    def pool(x):
        return F.avg_pool2d(x,32,32).flatten(2)
    area=pool(mask)
    mean=pool(mask*channels)/area.clamp_min(.001)
    var=pool(mask*channels.square())/area.clamp_min(.001)-mean.square()
    return torch.cat([mean,var.clamp_min(0).sqrt(),area],dim=1)


def maps(images):
    data={}
    rows=list(images[images.phase.isin(['acetic','iodine'])].itertuples())
    for start in range(0,len(rows),64):
        selected=rows[start:start+64]
        tensors=[]
        for row in selected:
            with Image.open(row.cache_image_path) as im:
                tensors.append(torch.from_numpy(np.array(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))))
        grids=color_map(torch.stack(tensors).permute(0,3,1,2).float()/255.)
        for row,grid in zip(selected,grids):
            data[row.case_id,row.phase]=grid
    return data


def features(pair,lookup):
    color=torch.stack([torch.stack([lookup[cid,k] for k in ('acetic','iodine')]) for cid in pair['ids']])
    heat=pair['heat'].float()
    mask=color[:,:,-1]
    channels=color[:,:,:-1]
    w=normalized(heat.square()*mask)
    bg=normalized((1-heat).square()*mask)
    foreground=(channels*w[:,:,None,:]).sum(-1)
    background=(channels*bg[:,:,None,:]).sum(-1)
    spread=(((channels-foreground[...,None])**2)*w[:,:,None,:]).sum(-1).sqrt()
    return torch.cat([foreground.flatten(1),(foreground-background).flatten(1),spread.flatten(1)],1).numpy().astype(float)


def uniform_extent(p,original):
    # Equivalent to replacing every cross-stain match with 1/16.
    x=original.copy()
    avg=p['patch_heat'].float().mean(2).numpy()
    x[:,8:10]=avg
    x[:,13]=np.abs(avg[:,0]-avg[:,1])
    x[:,14]=1/16
    return x
