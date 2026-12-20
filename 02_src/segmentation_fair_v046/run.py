import argparse
import gc
import hashlib
import json
import math
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(__file__).resolve().parent
for folder in ('colpo_v2', 'strong_core_v4', 'structural_followup_v5',
               'structural_followup_v7', 'review_matched_v1', 'segmentation_v042'):
    sys.path.insert(0, str(ROOT / '02_src' / folder))

import train_v4 as core_training
import v7_train
from runtime import close_loaders, data, setup
from seg_data import Split, source
from scoring import stats
from v4_dual import StrongSegmenter
from model import MultiScaleStainSegmenter
import run as matched

RUNS = ROOT / '05_runs/segmentation_fair_v046'
SEEDS = (2026, 2027, 2028)
FOLDS = tuple(range(5))
VIEWS = ((), (3,), (2,), (2, 3))
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes() + Path(SRC / 'model.py').read_bytes()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)


def make(fold, seed, arm):
    # v7 S5 is the fixed stronger-geometry recipe used by the matched R34-U-Net.
    raw, _, _, loaders, _ = v7_train.make('S5', fold, seed)
    model = (raw if arm == 'baseline' else
             MultiScaleStainSegmenter(raw.core)).cuda().to(memory_format=torch.channels_last)
    if arm == 'baseline':
        for parameter in model.structure.parameters():
            parameter.requires_grad_(False)
    encoder, decoder = [], []
    for name, parameter in model.core.named_parameters():
        (encoder if name.startswith(('stem', 'layer')) else decoder).append(parameter)
    groups = [
        {'params': encoder, 'lr': 3e-5},
        {'params': decoder, 'lr': 3e-4},
    ]
    if arm == 'multiscale':
        groups.append({'params': model.cross.parameters(), 'lr': 3e-4})
    optimizer = torch.optim.AdamW(groups, weight_decay=.001, fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: .1 + .9 * .5 * (1 + math.cos(math.pi * epoch / 45))
    )
    return model, optimizer, scheduler, loaders, arm == 'multiscale'


def contract():
    setup(2026)
    base = StrongSegmenter().cuda().eval()
    model = MultiScaleStainSegmenter(base.core).cuda().eval()
    x = torch.randn(2, 3, 224, 224, device='cuda')
    c = x.flip(0).contiguous()
    present = torch.tensor([True, False], device='cuda')
    with torch.inference_mode(), torch.autocast('cuda'):
        y = model(x, enabled=True, companion_images=c, has_companion=present)['mask_logits']
    assert y.shape == (2, 1, 224, 224) and torch.isfinite(y).all()
    print('contract passed', tuple(y.shape), flush=True)


def train_one(fold, seed, arm, max_epochs=45):
    out = RUNS / arm / f'seed{seed}' / f'fold{fold}'
    checkpoint, report_path = out / 'model.pt', out / 'train_metrics.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        assert report['checkpoint_sha256'] == sha(checkpoint)
        assert report['script_sha256'] == SCRIPT_SHA
        return
    if checkpoint.exists():
        raise RuntimeError(f'orphan checkpoint requires review: {checkpoint}')
    setup(seed + 100 * fold)
    model, optimizer, scheduler, loaders, proposed = make(fold, seed, arm)
    ema = matched.EMA(model)
    scaler = torch.amp.GradScaler('cuda')
    history, best, best_epoch, patience, state = [], -1., 0, 8, None
    start = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        v7_train.freeze_statistics(model, 'S5')
        optimizer.zero_grad(set_to_none=True)
        # Resetting this seed reproduces the geometry and sample order for any arm
        # with the same fold, seed, and epoch.
        torch.manual_seed(seed * 1000 + fold * 100 + epoch)
        torch.cuda.manual_seed_all(seed * 1000 + fold * 100 + epoch)
        losses, first = [], None
        for batch in loaders[0]:
            result, loss, target, x = matched.forward(
                model, batch, 'segmentation', 'full' if proposed else 'core'
            )
            if first is None:
                first = {'image': core_training.tensor_sha(x),
                         'target': core_training.tensor_sha(target)}
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            before = scaler.get_scale()
            scaler.update()
            successful = scaler.get_scale() >= before
            ema.update(model, successful)
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
        scheduler.step()
        with ema.apply(model):
            validation, _ = matched.evaluate(model, loaders[1], 'segmentation',
                                              'full' if proposed else 'core')
        row = {'epoch': epoch, 'loss': float(np.mean(losses)), 'validation': validation,
               'first_batch_sha256': first, 'seconds': time.time() - start}
        history.append(row)
        print(json.dumps({'seed': seed, 'fold': fold, **row}), flush=True)
        score = float(validation['Dice'])
        if score > best:
            best, best_epoch, patience = score, epoch, 8
            state = {key: value.detach().cpu().clone() for key, value in ema.shadow.items()}
        else:
            patience -= 1
        save(out / 'progress.json', {'history': history, 'best_epoch': best_epoch})
        if patience == 0:
            break
    model.load_state_dict(state)
    report = {'stage': 'frozen', 'fold': fold, 'seed': seed, 'best_epoch': best_epoch,
              'epochs': len(history), 'validation_dice': best, 'history': history,
              'script_sha256': SCRIPT_SHA, 'data_source': source(),
              'training_folds': sorted(set(range(5)) - {fold, (fold + 1) % 5}),
              'validation_fold': (fold + 1) % 5, 'held_out_fold': fold,
        'arm': arm, 'dino_used': False, 'test_time_views': 4}
    temp = checkpoint.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(checkpoint)
    report['checkpoint_sha256'] = sha(checkpoint)
    save(report_path, report)
    close_loaders(loaders)
    del model, optimizer, scheduler, loaders, ema
    gc.collect()
    torch.cuda.empty_cache()


@torch.inference_mode()
def predict(model, d, proposed):
    model.eval()
    output = []
    for ix in torch.arange(len(d.x), device='cuda').split(8):
        x, c, ok = d.x[ix], d.c[ix], d.ok[ix]
        views = []
        for flip in VIEWS:
            xv = x.flip(flip).contiguous(memory_format=torch.channels_last) if flip else x
            cv = c.flip(flip).contiguous(memory_format=torch.channels_last) if flip else c
            with torch.autocast('cuda'):
                if proposed:
                    logits = model(xv, enabled=True, companion_images=cv,
                                   has_companion=ok)['mask_logits']
                else:
                    logits = model.core(xv)
            value = logits.float().sigmoid()
            views.append(value.flip(flip) if flip else value)
        output.append(torch.stack(views).mean(0).cpu())
    return torch.cat(output)


def evaluate_outer():
    rows = {'baseline': [], 'multiscale': []}
    for seed in SEEDS:
        for fold in FOLDS:
            setup(seed + 100 * fold)
            d = Split(fold, 'outer')
            baseline = StrongSegmenter().cuda().to(memory_format=torch.channels_last).eval()
            base_path = RUNS / 'baseline' / f'seed{seed}' / f'fold{fold}' / 'model.pt'
            baseline.load_state_dict(torch.load(base_path, map_location='cpu', weights_only=True))
            candidate_path = RUNS / 'multiscale' / f'seed{seed}' / f'fold{fold}' / 'model.pt'
            candidate = MultiScaleStainSegmenter(StrongSegmenter().core).cuda().to(
                memory_format=torch.channels_last).eval()
            candidate.load_state_dict(torch.load(candidate_path, map_location='cpu', weights_only=True))
            for name, net, proposed in [('baseline', baseline, False),
                                        ('multiscale', candidate, True)]:
                probability = predict(net, d, proposed)
                values = stats(probability, d.y.cpu())
                values['id'] = d.frame.image_id.to_numpy()
                values['group'] = d.frame.identity_key.to_numpy()
                values['fold'] = fold
                values['seed'] = seed
                rows[name].append(values)
            del baseline, candidate, d
            gc.collect()
            torch.cuda.empty_cache()
    for name in rows:
        frame = pd.concat(rows[name], ignore_index=True)
        frame.to_csv(RUNS / f'{name}_outer_tta.csv', index=False)
    paired = pd.read_csv(RUNS / 'baseline_outer_tta.csv').merge(
        pd.read_csv(RUNS / 'multiscale_outer_tta.csv'),
        on=['id', 'group', 'fold', 'seed'], suffixes=('_base', '_proposed'),
        validate='one_to_one')
    assert len(paired) == 3 * 1044 and paired.group.nunique() == 524
    paired['dice_delta'] = paired.dice_proposed - paired.dice_base
    paired['iou_delta'] = paired.iou_proposed - paired.iou_base
    groups = paired.group.unique()
    by_group = {group: paired.index[paired.group == group].to_numpy() for group in groups}
    rng = np.random.default_rng(20261220)
    draw = rng.integers(0, len(groups), size=(5000, len(groups)))
    intervals = {metric: [] for metric in ('dice_delta', 'iou_delta')}
    for sample in draw:
        take = np.concatenate([by_group[groups[i]] for i in sample])
        for metric in intervals:
            intervals[metric].append(paired.loc[take, metric].mean())
    summary = {}
    for arm, frame in [('baseline', pd.read_csv(RUNS / 'baseline_outer_tta.csv')),
                       ('multiscale', pd.read_csv(RUNS / 'multiscale_outer_tta.csv'))]:
        seeds = frame.groupby('seed')[['dice', 'iou']].mean()
        summary[arm] = {metric: {'mean': float(seeds[metric].mean()),
                                  'sd': float(seeds[metric].std(ddof=1)),
                                  'by_seed': seeds[metric].tolist()}
                        for metric in ('dice', 'iou')}
    summary['paired_difference'] = {
        metric: {'mean': float(paired[metric].mean()),
                 'ci95': np.quantile(values, [.025, .975]).tolist()}
        for metric, values in intervals.items()
    }
    summary['protocol'] = {'training_data': 'same three folds', 'validation': 'same one fold',
                           'held_out': 'same untouched fold', 'test_time_augmentation':
                           'identity plus horizontal, vertical, and combined flips on both arms',
                           'seeds': SEEDS, 'groups': 524, 'images': 1044,
                           'dino_used': False}
    save(RUNS / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    global RUNS
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--smoke-train', action='store_true')
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if args.smoke_train:
        RUNS = ROOT / '05_runs/segmentation_fair_v046_smoke'
    RUNS.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        contract()
    if args.smoke_train:
        for arm in ('baseline', 'multiscale'):
            train_one(0, 2026, arm, max_epochs=1)
    if args.train:
        for seed in SEEDS:
            for fold in FOLDS:
                for arm in ('baseline', 'multiscale'):
                    train_one(fold, seed, arm)
        evaluate_outer()
    if args.evaluate:
        evaluate_outer()


if __name__ == '__main__':
    main()
