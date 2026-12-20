"""Verify response provenance and export aggregate measurements only."""
from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score

import inference as api
sys.path.insert(0, str(api.HERE.parent))
from attention_v034.report import score_draws

HOME = api.ROOT / '09_foundation_reference'
MAL = api.ROOT / '10_malhari'
EXPORT = api.ROOT / '06_reports/export/qwen_reference_v035'


def read(path):
    return json.loads(path.read_bytes())


def huatuo(name, cases):
    if name == 'Private':
        summary, receipt, folder = HOME/'summary.json', HOME/'COMPLETE.json', HOME/'predictions_restricted'
    else:
        summary, receipt, folder = MAL/'foundation_summary.json', MAL/'FOUNDATION_COMPLETE.json', MAL/'foundation/predictions'
    assert api.sha(summary.read_bytes()) == read(receipt)['summary_sha256']
    rows = [read(path) for path in folder.glob('*.json')]
    assert len(rows) == len(cases) and set(cases) == {row['case_id'] for row in rows}
    for row in rows:
        assert len(row['counterbalanced_scores']) == 2
        assert 0 <= row['score'] <= 1
        assert math.isclose(row['score'], np.mean(row['counterbalanced_scores']),abs_tol=1e-6)
    return {row['case_id']:row['score'] for row in rows}


def verify(name, cases, digest):
    labels = {}
    with (api.SOURCES[name]/'cases.csv').open() as f:
        for row in csv.DictReader(f):
            cid = row['case_id']
            assert cid not in labels
            labels[cid] = (int(row['binary_label']),row['identity_key'] if name=='Private' else cid)
    assert labels.keys() == cases.keys()
    kept, failures, processed = {}, Counter(), set()
    for cid, rows in sorted(cases.items()):
        pixels = api.sha(json.dumps(api.content(name,rows)).encode())
        pair = []
        for order,letter in enumerate(api.PROMPT['positive_letters']):
            path = api.file_for(name,cid,order)
            record = read(path)
            processed.add(path)
            assert record['release']==digest and record['pixels']==pixels
            assert record['order']==order and record['n_images']==len(rows)
            if 'unavailable' in record:
                reason = record['unavailable']
                assert reason in ('invalid_answer','data_inspection_failed')
                failures[reason] += 1
                break
            mass = record['a']+record['b']
            assert 0 < mass <= 1.00001 and math.isclose(record['mass'],mass)
            assert math.isclose(record['score'],record[letter.lower()]/mass)
            assert record['both'] == (min(record['a'],record['b'])>0)
            assert record['image_tokens']>0 and 0<=record['score']<=1
            pair.append(record)
        if len(pair)==2:
            kept[cid]=pair
    assert processed==set((api.WORK/name).glob('*.json'))
    assert len(cases)==len(kept)+sum(failures.values())
    return labels,kept,dict(failures),len(processed)


def metrics(ids, labels, scores):
    y = np.array([labels[c][0] for c in ids])
    p = np.array([scores[c] for c in ids])
    g,ix = np.unique([labels[c][1] for c in ids],return_inverse=True)
    assert len(np.unique(y))==2
    rng = np.random.default_rng(api.PROMPT['bootstrap_seed'])
    weights = rng.multinomial(len(g),np.full(len(g),1/len(g)),size=5000)[:,ix]
    valid = (weights@y>0)&(weights@(1-y)>0)
    boots = np.concatenate([score_draws(y,p,w) for w in np.array_split(weights[valid],25)])
    point = [roc_auc_score(y,p),average_precision_score(y,p)]
    np.testing.assert_allclose(point,score_draws(y,p,np.ones((1,len(y))))[0])
    pred = p>=0.5
    tp,tn = int(pred@y),int((~pred)@(1-y))
    pos,neg = int(y.sum()),int((1-y).sum())
    return dict(n=len(y),groups=len(g),positive=pos,negative=neg,AUROC=float(point[0]),AUPRC=float(point[1]),
                AUROC_CI=np.quantile(boots[:,0],[.025,.975]).tolist(),
                AUPRC_CI=np.quantile(boots[:,1],[.025,.975]).tolist(),draws=int(valid.sum()),
                tp=tp,tn=tn,fp=neg-tn,fn=pos-tp,accuracy=(tp+tn)/len(y),sensitivity=tp/pos,specificity=tn/neg)


def evaluate(name,digest):
    cases = api.cohort(name)
    old = huatuo(name,cases)
    labels,kept,failed,n = verify(name,cases,digest)
    scores = {c:(a['score']+b['score'])/2 for c,(a,b) in kept.items()}
    both = [c for c,(a,b) in kept.items() if a['both'] and b['both']]
    subset = metrics(both,labels,scores) if len({labels[c][0] for c in both})==2 else None
    full = metrics(sorted(cases),labels,old)
    assert (full['tp'],full['tn'])==((153,54) if name=='Private' else (19,6))
    # Retain the original bootstrap realizations for the two published full cohorts.
    if name=='Private':
        prior = read(HOME/'summary.json')
        observed,intervals = prior['metrics'],prior['CI95']
    else:
        prior = read(MAL/'foundation_summary.json')['results']['metrics']
        observed = {k:v['mean'] for k,v in prior.items()}
        intervals = {k:v['CI95'] for k,v in prior.items()}
    for key in ('AUROC','AUPRC'):
        assert math.isclose(observed[key],full[key])
        full[key+'_CI'] = intervals[key]
    # Opposite clinical answers after label reversal mean the same letter was selected.
    switches = sum(a['positive_answer'] != b['positive_answer'] for a,b in kept.values())
    return dict(attempted=len(cases),records=n,unavailable=failed,scored=len(kept),
                changed_category=switches,
                always_A=sum((not a['positive_answer']) and b['positive_answer'] for a,b in kept.values()),
                always_B=sum(a['positive_answer'] and (not b['positive_answer']) for a,b in kept.values()),
                mean_abs_order_difference=float(np.mean([abs(a['score']-b['score']) for a,b in kept.values()])),
                mean_mass=float(np.mean([r['mass'] for pair in kept.values() for r in pair])),
                passes_missing_option=sum(not r['both'] for pair in kept.values() for r in pair),
                both_options_cases=len(both),both_options_analysis=subset,
                qwen=metrics(list(kept),labels,scores),huatuo_same_cases=metrics(list(kept),labels,old),
                huatuo_all=full)


def main():
    os.umask(0o077)
    digest=api.freeze()
    receipt=read(api.WORK/'inference_done.json')
    assert receipt['release']==digest and receipt['exams']==612
    results={name:evaluate(name,digest) for name in api.ORDER}
    assert sum(r['records'] for r in results.values())==receipt['passes']
    for folder in (api.WORK,EXPORT):
        summary=folder/'summary.json'
        api.save(summary,results)
        api.save(folder/'COMPLETE.json',dict(model=api.MODEL,protocol=digest,examinations=612,
                  summary_sha256=api.sha(summary.read_bytes()),evaluator=api.sha(Path(__file__).read_bytes())))
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
