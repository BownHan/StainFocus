"""Native image classifiers use fixed arithmetic probability averaging per record."""
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import functional as F, InterpolationMode

NORMALIZE = transforms.Normalize([.485, .456, .406], [.229, .224, .225])


def augment(image, mask=None, segmentation=False):
    if random.random() < .5:
        image = F.hflip(image)
        mask = F.hflip(mask) if mask is not None else None
    angle, frac, lo, hi, amount = (15, .05, .9, 1.1, .1) if segmentation else (10, .03, .95, 1.05, .08)
    theta = random.uniform(-angle, angle)
    shift = [round(random.uniform(-frac, frac) * image.width), round(random.uniform(-frac, frac) * image.height)]
    scale = random.uniform(lo, hi)
    image = F.affine(image, theta, shift, scale, [0., 0.], interpolation=InterpolationMode.BILINEAR, fill=[124, 116, 104])
    if mask is not None:
        mask = F.affine(mask, theta, shift, scale, [0., 0.], interpolation=InterpolationMode.NEAREST, fill=0)
    image = F.adjust_brightness(image, random.uniform(1 - amount, 1 + amount))
    image = F.adjust_contrast(image, random.uniform(1 - amount, 1 + amount))
    return image, mask


class Records(Dataset):
    def __init__(self, cases, images, train=False):
        self.cases = cases.reset_index(drop=True)
        self.images = {k: v for k, v in images.groupby('case_id')}
        self.train = train

    def __len__(self):
        return len(self.cases)

    def __getitem__(self, index):
        row = self.cases.iloc[index]
        xs = []
        for r in self.images[row.case_id].sort_values('phase_index').itertuples():
            with Image.open(r.cache_image_path) as f:
                image = f.convert('RGB')
            if self.train:
                image, _ = augment(image)
            xs.append(NORMALIZE(F.to_tensor(F.resize(image, [224, 224]))))
        return torch.stack(xs), float(row.binary_label), row.case_id


def record_collate(rows):
    return (torch.cat([r[0] for r in rows]),
            torch.repeat_interleave(torch.arange(len(rows)), torch.tensor([len(r[0]) for r in rows])),
            torch.tensor([r[1] for r in rows]), [r[2] for r in rows])


def mean_probability(logits, record_index, n):
    sums = torch.zeros(n, device=logits.device, dtype=torch.float32)
    sums.index_add_(0, record_index, logits.float().sigmoid().flatten())
    return sums / torch.bincount(record_index, minlength=n).clamp_min(1)


class SegImages(Dataset):
    def __init__(self, frame, train=False):
        self.frame = frame.reset_index(drop=True)
        self.train = train

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.cache_image_path) as f:
            image = f.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
        with Image.open(row.cache_mask_path) as f:
            mask = f.convert('L').resize((224, 224), Image.Resampling.NEAREST)
        if self.train:
            image, mask = augment(image, mask, False)
        return NORMALIZE(F.to_tensor(image)), (F.to_tensor(mask) > 0).float(), index


class ROIChannelRecords(Records):
    """Kim-inspired RGB plus predicted ROI channel; no ground-truth mask input."""
    def __getitem__(self, index):
        row = self.cases.iloc[index]
        xs = []
        for r in self.images[row.case_id].sort_values('phase_index').itertuples():
            with Image.open(r.cache_image_path) as f:
                image = f.convert('RGB')
            with Image.open(r.pred_mask_path) as f:
                mask = f.convert('L').resize(image.size, Image.Resampling.NEAREST)
            if self.train:
                image, mask = augment(image, mask, False)
            rgb = NORMALIZE(F.to_tensor(F.resize(image, [224, 224])))
            roi = (F.to_tensor(F.resize(mask, [224, 224], interpolation=InterpolationMode.NEAREST)) > 0).float()
            xs.append(torch.cat([rgb, roi]))
        return torch.stack(xs), float(row.binary_label), row.case_id


class SegmentationInputs(Dataset):
    """Image-only preprocessing for frozen segmentation used as classifier input."""
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        with Image.open(self.frame.iloc[index].cache_image_path) as f:
            image = f.convert('RGB').resize((224, 224), Image.Resampling.BILINEAR)
        return NORMALIZE(F.to_tensor(image)), index
