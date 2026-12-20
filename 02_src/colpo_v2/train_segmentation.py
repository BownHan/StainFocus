"""Three-fold training / next-fold validation matched to the dual-task main model."""
import gc
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import SegImages
from runtime import RUNS, close_loaders, data, partition, save, setup
from segmenters import build


def segmentation_loss(logits, target):
    p = logits.float().sigmoid()
    axes = (1, 2, 3)
    dice = (2 * (p * target).sum(axes) + 1) / (p.sum(axes) + target.sum(axes) + 1)
    return torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target) + (1 - dice).mean()


def evaluate(model, loader):
    model.eval()
    dices, ious = [], []
    with torch.inference_mode():
        for x, y, _ in loader:
            with torch.autocast('cuda'):
                pred = model(x.cuda()).float().sigmoid() >= .5
            gt = y.cuda() > 0
            intersection = (pred & gt).sum((1, 2, 3)).float()
            total = pred.sum((1, 2, 3)) + gt.sum((1, 2, 3))
            union = (pred | gt).sum((1, 2, 3))
            dices.extend(torch.where(total > 0, 2 * intersection / total, 1.).cpu().tolist())
            ious.extend(torch.where(union > 0, intersection / union, 1.).cpu().tolist())
    return float(np.mean(dices)), float(np.mean(ious))


def fit(name, outer, seed):
    out = RUNS / f'segmentation/{name}/seed{seed}/fold{outer}'
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'train_metrics.json').exists():
        return
    setup(seed + outer * 100)
    images, cases = data()
    train, val, _ = partition(cases, outer)
    frames = [images[images.case_id.isin(c.case_id)] for c in [train, val]]
    loaders = [DataLoader(SegImages(f, i == 0), batch_size=8, shuffle=i == 0, num_workers=2,
                          pin_memory=True, persistent_workers=True) for i, f in enumerate(frames)]
    model = build(name).cuda()
    if name == 'resnet34_unet_imagenet':
        encoder_ids = {id(p) for n, p in model.named_parameters() if n.startswith(('stem', 'layer'))}
        opt = torch.optim.AdamW([
            {'params': [p for p in model.parameters() if id(p) in encoder_ids], 'lr': 3e-5},
            {'params': [p for p in model.parameters() if id(p) not in encoder_ids], 'lr': 3e-4},
        ], weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')
    history, best, patience, start = [], -1., 6, time.time()
    for epoch in range(1, 31):
        model.train()
        losses = []
        for x, y, _ in loaders[0]:
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                loss = segmentation_loss(model(x.cuda()), y.cuda())
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(opt)
            scaler.update()
            losses.append(loss.item())
        dice, iou = evaluate(model, loaders[1])
        entry = {'epoch': epoch, 'loss': float(np.mean(losses)), 'inner_Dice': dice, 'inner_IoU': iou, 'elapsed': time.time() - start}
        history.append(entry)
        print(name, outer, seed, json.dumps(entry), flush=True)
        if dice > best:
            best, best_epoch, patience = dice, epoch, 6
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience -= 1
        save(out / 'progress.json', {'stage': 'inner_training', 'history': history})
        if patience == 0:
            break
    report = {'model': name, 'outer': outer, 'seed': seed, 'best_epoch': best_epoch, 'inner_Dice': best,
              'parameters': sum(p.numel() for p in model.parameters()), 'seconds': time.time() - start,
              'history': history, 'outer_evaluated': False, 'pretraining': 'ImageNet-1K V1 R34 encoder' if name == 'resnet34_unet_imagenet' else 'none; classical comparator random initialized',
              'train_images': len(frames[0]), 'validation_images': len(frames[1])}
    torch.save({'model': state, 'report': report}, out / 'model.pt')
    save(out / 'train_metrics.json', report)
    close_loaders(loaders)
    del loaders, model, opt, state
    gc.collect()
    torch.cuda.empty_cache()
