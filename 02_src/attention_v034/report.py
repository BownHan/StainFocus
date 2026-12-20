"""Group-bootstrap paired comparisons, pooled across folds within seed."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

HERE = Path(__file__).resolve().parent
P = json.loads((HERE/"protocol.json").read_text())
ROOT = HERE.parents[1]
OUT = ROOT/"06_reports/export"/P["name"]
RUN = ROOT/"05_runs"


def predictions(name):
    base = {"original":"review_matched_v1/fits/classification/full",
            "without_cross":"word_revision_v031/fits/classification/without_cross",
            "resnet18":"review_matched_v1/fits/classification/core"}.get(name,
                      P["name"]+"/fits/classification/"+name)
    frames = []
    for s in P["seeds"]:
        for f in P["folds"]:
            folder = RUN/base/f"seed{s}/fold{f}"
            frame = pd.read_csv(folder/"outer_predictions_restricted.csv", dtype={"id":str,"group":str})
            assert frame.seed.eq(s).all() and frame.fold.eq(f).all()
            frame["threshold"] = json.loads((folder/"train_metrics.json").read_text())["threshold"]
            frames.append(frame)
    data = pd.concat(frames).sort_values(["seed","id"]).reset_index(drop=True)
    assert not data.duplicated(["seed","id"]).any()
    assert data.groupby("group").fold.nunique().max()==1
    assert data.probability.between(0,1).all()
    return data


def score_draws(y,p,w):
    """Weighted Mann-Whitney AUROC and step AP. Collapse equal scores."""
    order = np.argsort(-p)
    starts = np.r_[0,np.flatnonzero(np.diff(p[order]))+1]
    a = np.add.reduceat((w*y)[:,order],starts,axis=1)
    b = np.add.reduceat((w*(1-y))[:,order],starts,axis=1)
    tp, fp = a.cumsum(1), b.cumsum(1)
    auc = ((tp-.5*a)*b).sum(1)/(tp[:,-1]*fp[:,-1])
    ap = (a*tp/np.maximum(1,tp+fp)).sum(1)/tp[:,-1]
    return np.column_stack([auc,ap])


def evaluate(frames, contrasts, expected):
    base = next(iter(frames.values()))
    fields = ["seed","fold","group","id","label"]
    assert all(df[fields].equals(base[fields]) for df in frames.values())
    parts = [base[base.seed==s].reset_index(drop=True) for s in P["seeds"]]
    assert all(part[fields[1:]].equals(parts[0][fields[1:]]) for part in parts)
    ref = parts[0]
    assert len(ref)==expected
    y = ref.label.to_numpy()
    groups, ix = np.unique(ref.group,return_inverse=True)
    rng = np.random.default_rng(P["bootstrap"]["seed"])
    draws = rng.multinomial(len(groups), np.full(len(groups),1/len(groups)),size=P["bootstrap"]["draws"])
    weights = draws[:,ix]
    assert ((weights@y)>0).all() and ((weights@(1-y))>0).all()
    metric_names = ["AUROC","AUPRC","accuracy","sensitivity","specificity"]
    summary = dict(n=len(ref),groups=len(groups),positives=int(y.sum()),methods={},contrasts={})
    boots = {}
    for key, data in frames.items():
        values, samples = [], []
        for s in P["seeds"]:
            frame = data[data.seed==s]
            p = frame.probability.to_numpy()
            pred = p>=frame.threshold.to_numpy()
            values.append([roc_auc_score(y,p),average_precision_score(y,p),np.mean(pred==y),
                           pred[y==1].mean(),1-pred[y==0].mean()])
            samples.append(np.concatenate([score_draws(y,p,w) for w in np.array_split(weights,25)]))
        boots[key] = np.mean(samples,0)
        summary["methods"][key] = {k:dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)))
                                      for k,v in zip(metric_names,np.transpose(values))}
    for a,b in contrasts:
        result = {}
        for i,m in enumerate(metric_names[:2]):
            result[m] = dict(delta=summary["methods"][a][m]["mean"]-summary["methods"][b][m]["mean"],
                         ci95=np.quantile(boots[a][:,i]-boots[b][:,i],[.025,.975]).tolist())
        summary["contrasts"][a+" minus "+b] = result
    return summary


def summarize():
    whole = {v:predictions(v) for v in ("original","without_cross","resnet18","all_guided","all_cosine")}
    paired = {v:predictions(v) for v in P["variants"] if v.startswith("pair_")}
    result = {"all":evaluate(whole,[("all_guided",b) for b in ("original","without_cross","resnet18","all_cosine")]
                           +[("all_cosine","without_cross"),("all_cosine","original")],580),
              "paired_retrained":evaluate(paired,[("pair_original","pair_mmtc"),("pair_guided","pair_mmtc"),
                    ("pair_guided","pair_original"),("pair_guided","pair_without_cross"),
                    ("pair_original","pair_without_cross")],415)}
    ids = set(paired["pair_mmtc"].id)
    for flag,n in [(True,415),(False,165)]:
        subset = {k:v[v.id.isin(ids)==flag].reset_index(drop=True) for k,v in whole.items()}
        result["both_stains" if flag else "missing_stain"] = evaluate(subset,
                         [("all_guided","without_cross"),("original","without_cross"),("all_guided","original")],n)
    OUT.mkdir(parents=True,exist_ok=True)
    temp = OUT/"results.tmp"
    temp.write_text(json.dumps(result,indent=2,allow_nan=False))
    temp.replace(OUT/"results.json")


if __name__=="__main__":
    summarize()
