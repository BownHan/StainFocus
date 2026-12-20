"""Classification-only changes. No lesion mask is an inference input."""
import types

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights


def spatial_exchange(layer, deep, phases, records, logits=None, statistics=None):
    """Bound cosine scores, add a soft companion prior, preserve missing phases."""
    pairs = ((records[:, None] == records[None, :]) &
             ((phases[:, None] + phases[None, :]) == 3) &
             (phases[:, None] != 0) & (phases[None, :] != 0))
    if (pairs.sum(1) > 1).any():
        raise ValueError("Ambiguous companion phase")
    src, dst = pairs.nonzero(as_tuple=True)
    if not src.numel():
        return deep
    tokens = deep.flatten(2).transpose(1, 2)
    q = F.normalize(layer.query(tokens[src]).float(), dim=-1)
    k = F.normalize(layer.key(tokens[dst]).float(), dim=-1)
    with torch.autocast(device_type=deep.device.type, enabled=False):
        scores = 8.0 * (q @ k.transpose(1, 2))
        if logits is not None:
            # Stop the classifier from directly optimizing the auxiliary ROI prior.
            prior = .05 + .95 * logits.detach().float().flatten(1).sigmoid()
            scores = scores + prior[dst, None, :].log()
        weights = scores.softmax(-1)
    if statistics is not None:
        statistics(src, dst, weights.detach())
    context = weights @ layer.value(tokens[dst])
    update = torch.zeros_like(tokens).index_copy(0, src, context.to(tokens.dtype))
    return deep + layer.gamma * update.transpose(1, 2).reshape_as(deep)


def attach(model, variant, statistics=None):
    if variant == "original":
        return
    if variant not in ("guided", "cosine", "without_cross"):
        raise ValueError(variant)

    def forward(layer, deep, phases, records):
        if variant == "without_cross":
            return deep
        logits = model.structure.heatmap(deep) if variant == "guided" else None
        return spatial_exchange(layer, deep, phases, records, logits, statistics)
    model.structure.cross.forward = types.MethodType(forward, model.structure.cross)


class ImageFusion(nn.Module):
    """Yan et al., Eqs. 5–8 with a singleton key, post-norm residual and FFN."""
    def __init__(self, d=256, heads=8):
        super().__init__()
        self.mha = nn.MultiheadAttention(d, heads, dropout=0., batch_first=True)
        self.norm1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2*d), nn.ReLU(), nn.Linear(2*d, d))
        self.norm2 = nn.LayerNorm(d)

    def forward(self, acetic, iodine):
        q, kv = acetic[:, None], iodine[:, None]
        # Explicit attention avoids backend-dependent fused kernels.
        value = self.mha(q, kv, kv, need_weights=True)[0]
        h = self.norm1(q + value)
        return self.norm2(h + self.mlp(h)).squeeze(1)


class StaticMMTC(nn.Module):
    """One acid and one iodine frame, no temporal or clinical features."""
    def __init__(self):
        super().__init__()
        self.encoders = nn.ModuleList()
        for _ in range(2):
            net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            net.fc = nn.Identity()
            self.encoders.append(net)
        self.project = nn.ModuleList([nn.Linear(512, 256) for _ in range(2)])
        self.afm = ImageFusion()
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    @property
    def core(self):
        return self.encoders

    def forward(self, x, records, phases, n):
        if len(x) != 2*n:
            raise ValueError("Expected exactly one pair per examination")
        vectors = []
        for i in (0, 1):
            chosen = phases == i+1
            if not torch.equal(records[chosen], torch.arange(n, device=records.device)):
                raise ValueError("Missing or unordered pairs")
            vectors.append(self.project[i](self.encoders[i](x[chosen])))
        return self.head(self.afm(*vectors)).flatten()
