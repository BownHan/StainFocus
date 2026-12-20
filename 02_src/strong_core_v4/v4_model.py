"""Unmodified strong segmentation core and a detached classification sidecar.

Prototype only: no trainer, data split changes, or new evaluation is run here.
The complete core is the original ResNet34UNet class, not a reimplementation.
"""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

from segmenters import ResNet34UNet


@dataclass(frozen=True)
class SidecarInput:
    highres: torch.Tensor
    phases: torch.Tensor
    records: torch.Tensor
    n_records: int


class CrossViewSidecar(nn.Module):
    """Historical 49-token cross-view adaptation, confined to classification."""
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(512, 128)
        self.key = nn.Linear(512, 128)
        self.value = nn.Linear(512, 512)
        self.gamma = nn.Parameter(torch.tensor(.1))

    def forward(self, deep, phases, records):
        outputs = []
        for i in range(len(deep)):
            phase = int(phases[i])
            other = torch.where((records == records[i]) & (phases == (2 if phase == 1 else 1)))[0]
            if phase in (1, 2) and len(other):
                q = deep[i:i + 1].flatten(2).transpose(1, 2)
                k = deep[other[:1]].flatten(2).transpose(1, 2)
                attention = ((self.query(q) @ self.key(k).transpose(-1, -2)) / 128**.5).softmax(-1)
                attended = (attention @ self.value(k)).transpose(1, 2).reshape_as(deep[i:i + 1])
                outputs.append(deep[i:i + 1] + self.gamma * attended)
            else:
                outputs.append(deep[i:i + 1])
        return torch.cat(outputs)


def record_mean(features, records, n_records):
    sums = features.new_zeros((n_records, features.shape[1]))
    sums.index_add_(0, records, features)
    return sums / torch.bincount(records, minlength=n_records).clamp_min(1)[:, None]


class ClassificationSidecar(nn.Module):
    """Image-derived local crops; no reference masks in forward or objectives."""
    def __init__(self):
        super().__init__()
        self.cross = CrossViewSidecar()
        self.heatmap = nn.Conv2d(512, 1, 1)
        self.local_encoder = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.local_encoder.fc = nn.Identity()
        self.global_head = nn.Linear(512, 1)
        self.local_head = nn.Linear(512, 1)
        self.fusion_head = nn.Linear(512, 1)

    def forward(self, deep, inputs, *, use_crossview=True, use_local=True):
        if inputs.highres.shape != (len(deep), 3, 384, 384):
            raise ValueError('Local sidecar requires one normalized 384-square image per core input')
        if inputs.records.dtype != torch.long or inputs.phases.dtype != torch.long:
            raise ValueError('Record and phase indices must be int64')
        if inputs.records.shape != (len(deep),) or inputs.phases.shape != (len(deep),):
            raise ValueError('Metadata must match the actual images')
        if set(inputs.records.tolist()) != set(range(inputs.n_records)):
            raise ValueError('Every declared record must have at least one actual image')
        if not set(inputs.phases.tolist()).issubset({0, 1, 2}):
            raise ValueError('Only native/acetic/iodine indices are valid')
        for record in range(inputs.n_records):
            phases = inputs.phases[inputs.records == record].tolist()
            if len(set(phases)) != len(phases):
                raise ValueError('Duplicate phases require an explicit protocol; no silent first-image selection')
        detached = deep.detach()
        enhanced = self.cross(detached, inputs.phases, inputs.records) if use_crossview else detached
        glob = record_mean(enhanced.mean((2, 3)), inputs.records, inputs.n_records)
        if not use_local:
            return {'fusion': self.fusion_head(glob).flatten(),
                    'global': self.global_head(glob).flatten(), 'local': None,
                    'patch_count': 0}
        # No ROI supervision is added to the core. A separate sidecar heatmap
        # has a classification-side auxiliary objective only if later specified.
        heat = F.interpolate(self.heatmap(detached).sigmoid(), (224, 224), mode='bilinear', align_corners=False)
        scores = F.avg_pool2d(heat, 56, 56).flatten(1)
        patches, patch_records = [], []
        for record in range(inputs.n_records):
            valid = torch.where(inputs.records == record)[0]
            stain = valid[inputs.phases[valid] != 0]
            for index in (stain if len(stain) else valid):
                for cell in scores[index].topk(4, sorted=True).indices:
                    row, col = int(cell) // 4, int(cell) % 4
                    crop = inputs.highres[index:index + 1, :, row*96:(row+1)*96, col*96:(col+1)*96]
                    patches.append(F.interpolate(crop, (112, 112), mode='bilinear', align_corners=False))
                    patch_records.append(record)
        local = record_mean(self.local_encoder(torch.cat(patches)),
                            torch.tensor(patch_records, device=inputs.records.device), inputs.n_records)
        return {'fusion': self.fusion_head(glob + local).flatten(),
                'global': self.global_head(glob).flatten(), 'local': self.local_head(local).flatten(),
                'patch_count': len(patch_records)}


class StrongCoreWithSidecar(nn.Module):
    def __init__(self, *, build_sidecar=True):
        super().__init__()
        # Construct the complete original baseline FIRST. Extra modules cannot
        # alter its random decoder initialization or downstream sampler RNG.
        self.core = ResNet34UNet()
        with torch.random.fork_rng(devices=[]):
            self.sidecar = ClassificationSidecar() if build_sidecar else None

    def forward(self, images, *, sidecar_input=None, enable_sidecar=False,
                use_crossview=True, use_local=True):
        if not enable_sidecar:
            return {'mask_logits': self.core(images), 'classification': None}
        if self.sidecar is None or sidecar_input is None:
            raise ValueError('Enabled sidecar requires built modules and explicit image-only metadata')
        features = []
        # The original core forward remains untouched, including arbitrary
        # input-size recovery. This hook reads its single actual layer4 output.
        handle = self.core.layer4.register_forward_hook(lambda _m, _a, output: features.append(output.detach()))
        try:
            logits = self.core(images)
        finally:
            handle.remove()
        if len(features) != 1:
            raise RuntimeError('Expected exactly one core encoder call')
        classification = self.sidecar(features[0], sidecar_input,
                                      use_crossview=use_crossview, use_local=use_local)
        return {'mask_logits': logits, 'classification': classification}
