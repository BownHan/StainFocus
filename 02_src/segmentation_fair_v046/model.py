from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


@contextmanager
def frozen_encoder_read(core):
    modes = {m: m.training for m in core.modules()}
    core.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes.items():
            module.training = mode


class ScaleCrossAttention(nn.Module):
    def __init__(self, channels, width=32, query_side=14, key_side=14):
        super().__init__()
        self.query_side = query_side
        self.key_side = key_side
        self.query = nn.Conv2d(channels, width, 1, bias=False)
        self.key = nn.Conv2d(channels, width, 1, bias=False)
        self.value = nn.Conv2d(channels, width, 1, bias=False)
        self.project = nn.Conv2d(width, channels, 1, bias=False)
        self.scale = width ** -0.5
        self.gamma = nn.Parameter(torch.tensor(0.05))

    def forward(self, primary, companion, present):
        b, _, h, w = primary.shape
        qsize = (min(h, self.query_side), min(w, self.query_side))
        ksize = (min(companion.shape[-2], self.key_side), min(companion.shape[-1], self.key_side))
        def pool_exact(x, size):
            factor_h, factor_w = x.shape[-2] // size[0], x.shape[-1] // size[1]
            if (factor_h, factor_w) == (1, 1):
                return x
            if x.shape[-2] % size[0] or x.shape[-1] % size[1]:
                raise ValueError('Feature shapes must divide evenly at the attention grid')
            return F.avg_pool2d(x, kernel_size=(factor_h, factor_w),
                                stride=(factor_h, factor_w))

        q = self.query(pool_exact(primary, qsize)).flatten(2).transpose(1, 2)
        pooled = pool_exact(companion, ksize)
        k = self.key(pooled).flatten(2)
        v = self.value(pooled).flatten(2).transpose(1, 2)
        attention = torch.softmax(torch.bmm(q, k) * self.scale, dim=-1)
        context = torch.bmm(attention, v).transpose(1, 2).reshape(b, -1, *qsize)
        context = F.interpolate(context, (h, w), mode="bilinear", align_corners=False)
        context = self.project(context)
        return primary + self.gamma * context * present[:, None, None, None]


class MultiScaleStainSegmenter(nn.Module):
    """ResNet34-U-Net with cross-stain attention on encoder levels 1 to 4."""
    def __init__(self, core):
        super().__init__()
        self.core = core
        self.cross = nn.ModuleList([
            ScaleCrossAttention(c) for c in (64, 128, 256, 512)
        ])

    def encode(self, image):
        stem = self.core.stem(image)
        level1 = self.core.layer1(self.core.pool(stem))
        level2 = self.core.layer2(level1)
        level3 = self.core.layer3(level2)
        level4 = self.core.layer4(level3)
        return stem, level1, level2, level3, level4

    def forward(self, images, *, enabled=True, companion_images=None, has_companion=None):
        if not enabled:
            return {"mask_logits": self.core(images), "residual_logits": None}
        if companion_images is None or has_companion is None:
            raise ValueError("Actual companion images and flags are required")
        primary = self.encode(images)
        with frozen_encoder_read(self.core):
            companion = self.encode(companion_images)
        stem, level1, level2, level3, level4 = primary
        fused = [adapter(a, b, has_companion) for adapter, a, b in
                 zip(self.cross, (level1, level2, level3, level4),
                     (companion[1], companion[2], companion[3], companion[4]))]
        a, b, c, deep = fused
        x = deep
        for block, skip in zip(self.core.decode, (c, b, a, stem)):
            x = block(torch.cat([
                F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False),
                skip,
            ], dim=1))
        logits = self.core.output(self.core.full(
            F.interpolate(x, size=images.shape[-2:], mode="bilinear", align_corners=False)
        ))
        return {"mask_logits": logits, "residual_logits": None}
