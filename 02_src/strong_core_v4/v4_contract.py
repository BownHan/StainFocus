"""Baseline training contracts; no fit loop or clinical-data access.

Core and sidecar MUST have separate clipping/optimizer/scaler paths. A shared
norm clip or overflow decision can couple updates despite detached features.
"""
import torch

from data import SegImages
from train_segmentation import segmentation_loss


def baseline_dataset(frame, train=False):
    return SegImages(frame, train=train)


def core_optimizer(core):
    encoder_ids = {id(p) for name, p in core.named_parameters() if name.startswith(('stem', 'layer'))}
    return torch.optim.AdamW([
        {'params': [p for p in core.parameters() if id(p) in encoder_ids], 'lr': 3e-5},
        {'params': [p for p in core.parameters() if id(p) not in encoder_ids], 'lr': 3e-4},
    ], weight_decay=1e-4)


def objectives(result, target, *, class_target=None, pos_weight=None):
    segmentation = segmentation_loss(result['mask_logits'], target)
    classification = result.get('classification')
    if classification is None:
        # No zero-multiplied classification expression, mask auxiliary loss,
        # or alternative reduction is allowed in baseline mode.
        return {'segmentation': segmentation, 'classification': None}
    if class_target is None or pos_weight is None:
        raise ValueError('Classification targets and train-only class weight required')
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    value = criterion(classification['fusion'], class_target) + .5 * criterion(classification['global'], class_target)
    if classification['local'] is not None:
        value = value + .5 * criterion(classification['local'], class_target)
    return {'segmentation': segmentation, 'classification': value}
