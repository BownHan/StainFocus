"""Audit old checkpoint behavior on validation folds only. No raw cases exported."""
from pathlib import Path
import sys
import json
import math

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_matched_v1"))
import run as e
import torch
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = HERE.parents[1]
OUT = ROOT / "06_reports/export/attention_v034"
TASK = "classification"


def baseline(name, fold, seed):
    folder, variant = ("review_matched_v1", "full") if name == "full" else ("word_revision_v031", "without_cross")
    return ROOT / f"05_runs/{folder}/fits/classification/{variant}/seed{seed}/fold{fold}"


def attention_stats(layer, deep, phases, records, masks):
    values = []
    for i, phase in enumerate(phases.tolist()):
        if phase not in (1, 2):
            continue
        ix = torch.where((records == records[i]) & (phases == 3-phase))[0]
        if not len(ix):
            continue
        assert len(ix) == 1
        q, k = (deep[j].float().flatten(1).T for j in (i, int(ix.item())))
        logits = layer.query(q) @ layer.key(k).T / math.sqrt(128)
        a = logits.softmax(-1)
        mask = masks[ix.item()].flatten()
        own = masks[i].flatten()
        focused = (a @ mask)
        roi = (focused * own).sum() / own.sum().clamp_min(1e-8)
        updated = layer.gamma * (a @ layer.value(k))
        values.append([float(-(a * a.clamp_min(1e-12).log()).sum(1).mean()/math.log(49)),
                       float(mask.mean()), float(focused.mean()), float(roi),
                       float(updated.norm()/q.norm().clamp_min(1e-8)),float(a.max(-1).values.mean())])
    return values


@torch.inference_mode()
def diagnose(fold, seed):
    e.setup(seed + fold * 100)
    images, cases = e.data()
    _, val, _ = e.partition(cases, fold)
    data = e.ClassStructureRecords(val, images, False)
    loader = e.DataLoader(data, batch_size=8, collate_fn=e.class_structure_collate, num_workers=2)
    model = e.StrongClassifier().cuda().eval()
    folder = baseline("full",fold,seed)
    assert e.sha(folder/"model.pt") == json.loads((folder/"train_metrics.json").read_text())["checkpoint_sha256"]
    model.load_state_dict(torch.load(folder/"model.pt", map_location="cpu", weights_only=True))
    cross = model.structure.cross
    stats, labels, pred, suppressed = [], [], [], []
    for batch in loader:
        saved = []
        handle = cross.register_forward_pre_hook(lambda module, args: saved.append(args))
        scores = e.forward(model,batch,TASK,"full")[0]["probability"].float()
        handle.remove()
        masks = F.interpolate(batch[5].cuda(),(7,7),mode="area")
        stats.extend(attention_stats(cross,*saved[0],masks))
        handle = cross.register_forward_hook(lambda module, args, y: args[0])
        plain = e.forward(model,batch,TASK,"full")[0]["probability"].float()
        handle.remove()
        paired = torch.tensor([set(batch[6][batch[1]==i].tolist()) >= {1,2} for i in range(len(batch[2]))])
        assert torch.equal(scores[~paired], plain[~paired])
        labels.extend(batch[2][paired].tolist())
        pred.extend(scores[paired].tolist())
        suppressed.extend(plain[paired].tolist())
    names = ["normalized_entropy","roi_area","attention_roi_mass","roi_query_roi_mass","update_norm_ratio","top1_mass"]
    return dict(seed=seed, fold=fold, paired=len(labels), gamma=cross.gamma.item(),
                **dict(zip(names,np.mean(stats,0).tolist())),
                mean_abs_prob_change=float(np.abs(np.subtract(pred,suppressed)).mean()),
                paired_auc_change=roc_auc_score(labels,pred)-roc_auc_score(labels,suppressed),
                paired_ap_change=average_precision_score(labels,pred)-average_precision_score(labels,suppressed))


if __name__ == "__main__":
    rows = []
    for seed in range(2026,2029):
        for fold in range(5):
            row = diagnose(fold, seed)
            rows.append(row)
            print(row, flush=True)
    means = {k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("seed","fold","paired")}
    e.save(OUT/"validation_diagnostics.json", dict(rows=rows,means=means,
           note="Equal means across 15 validation folds. Suppression at inference is not retraining."))
    print(means)
