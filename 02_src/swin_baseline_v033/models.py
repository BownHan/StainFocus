"""Swin-T examination classifier using the existing baseline interface."""
import torch
from torch import nn
from torchvision.models import Swin_T_Weights, swin_t
from data import mean_probability


class Independent(nn.Module):
    def __init__(self, task, name, fold=0, seed=2026):
        super().__init__()
        if (task, name) != ('classification', 'swin_t'):
            raise ValueError((task, name))
        self.task = task
        self.name = name
        self.core = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
        self.core.head = nn.Linear(self.core.head.in_features, 1)

    def forward(self, images, records=None, n_records=None):
        return mean_probability(self.core(images), records, n_records)

    def training_statistics(self):
        # Swin-T uses LayerNorm, which has no running batch statistics.
        pass

    def optimizer(self):
        head = self.core.head
        head_ids = {id(parameter) for parameter in head.parameters()}
        return torch.optim.AdamW([
            {'params': [p for p in self.core.parameters() if id(p) not in head_ids], 'lr': 3e-5},
            {'params': head.parameters(), 'lr': 3e-4},
        ], weight_decay=0.01)
