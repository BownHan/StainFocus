"""Reuse the locked Private functions without writing to historical runs."""
import sys
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "review_matched_v1"))
import run as e
import torch
from v5_data import SynchronizedClassRecords
from v4_dual import weighted_probability_bce
from models import attach, StaticMMTC

P = json.loads((HERE/"protocol.json").read_text())
ROOT = HERE.parents[1]
RUN = ROOT / "05_runs" / P["name"]
OUT = ROOT / "06_reports/export" / P["name"]
TASK = "classification"
original_make, original_forward = e.make, e.forward
original_freeze = e.v7_train.freeze_statistics


def cohort(paired):
    images, cases = e.data()
    if paired:
        images = images[images.phase.isin(["acetic", "iodine"])]
        complete = images.groupby("case_id").phase.apply(lambda s: sorted(s) == ["acetic","iodine"])
        cases = cases[cases.case_id.isin(complete[complete].index)]
        images = images[images.case_id.isin(cases.case_id)]
        assert (len(cases), len(images), int(cases.binary_label.sum())) == (415, 830, 127)
    return images, cases


def make(task, variant, fold, seed):
    model, opt, schedule, loaders, weight = original_make(task, "full", fold, seed)
    scope, method = variant.split("_",1)
    if scope == "pair":
        e.close_loaders(loaders)
        images, cases = cohort(True)
        train, val, _ = e.partition(cases, fold)
        loaders = [e.DataLoader(SynchronizedClassRecords(split, images, i==0),
                    batch_size=(4 if i==0 else 8), shuffle=i==0, num_workers=2,
                    collate_fn=e.class_structure_collate, pin_memory=True, persistent_workers=True)
                   for i, split in enumerate([train,val])]
        npos = int(train.binary_label.sum())
        weight = math.sqrt((len(train)-npos)/npos)
    if method == "mmtc":
        # Keep the sampler and augmentation stream independent of architecture.
        with torch.random.fork_rng(devices=[]):
            model = StaticMMTC().cuda()
        ids = {id(p) for p in model.encoders.parameters()}
        opt = torch.optim.AdamW([dict(params=model.encoders.parameters(), lr=3e-5),
                dict(params=[p for p in model.parameters() if id(p) not in ids], lr=3e-4)], weight_decay=.01)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt,lambda ep:.1+.9*.5*(1+math.cos(math.pi*ep/P["epochs"])))
    else:
        attach(model, method)
    return model, opt, schedule, loaders, weight


def forward(model, batch, task, variant, weight=None):
    if not isinstance(model,StaticMMTC):
        return original_forward(model,batch,task,"full",weight)
    x, idx, target, _ = batch[:4]
    with torch.autocast("cuda"):
        logits = model(x.cuda(), idx.cuda(), batch[6].cuda(), len(target))
    p = logits.float().sigmoid()
    loss = weighted_probability_bce(p,target.cuda(),weight) if weight is not None else None
    return {"probability":p}, loss, target, x


def freeze(model, candidate):
    if not isinstance(model,StaticMMTC):
        return original_freeze(model,candidate)
    for module in model.encoders.modules():
        if isinstance(module,torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def configure():
    e.RUN, e.SOURCE, e.P, e.EXPORT = RUN, HERE, P, OUT
    e.make, e.forward, e.v7_train.freeze_statistics = make, forward, freeze


def check(variant, fold, seed, smoke=False):
    folder = e.directory(TASK,variant,fold,seed,smoke)
    r = json.loads((folder/"train_metrics.json").read_text())
    assert r["checkpoint_sha256"] == e.sha(folder/"model.pt")
    assert r["release_sha256"] == e.verify_release()
    assert all(h["updates"]>0 and math.isfinite(h["validation"]["AUROC"]) for h in r["history"])
    if variant.startswith("all_"):
        reference = ROOT/f"05_runs/review_matched_v1/fits/classification/full/seed{seed}/fold{fold}"
    else:
        reference = e.directory(TASK,"pair_mmtc",fold,seed,smoke)
    other = json.loads((reference/"train_metrics.json").read_text())
    assert r["first_batch"] == other["first_batch"], variant
    if variant.startswith("all_"):
        assert r["initial_core_sha256"] == other["initial_core_sha256"]
    return r


@torch.inference_mode()
def predict(variant, fold, seed, smoke=False):
    r = check(variant,fold,seed,smoke)
    directory = e.directory(TASK,variant,fold,seed,smoke)
    csv = directory / "outer_predictions_restricted.csv"
    if not smoke and csv.exists() and (directory/"outer_receipt.json").exists():
        assert e.sha(csv) == json.loads((directory/"outer_receipt.json").read_text())["sha256"]
        return
    e.setup(seed+100*fold)
    images, cases = cohort(variant.startswith("pair_"))
    _, val, test = e.partition(cases,fold)
    split = val if smoke else test
    model = StaticMMTC() if variant == "pair_mmtc" else e.StrongClassifier()
    if variant != "pair_mmtc":
        attach(model,variant.split("_",1)[1])
    model.load_state_dict(torch.load(directory/"model.pt",map_location="cpu",weights_only=True))
    loader = e.DataLoader(e.ClassStructureRecords(split,images,False),batch_size=8,
                collate_fn=e.class_structure_collate,num_workers=2)
    metrics, values = e.evaluate(model.cuda(),loader,TASK,variant,cases=cases,fold=fold,seed=seed)
    assert len(values) == len(split) and not values.id.duplicated().any()
    if smoke:
        assert abs(metrics["AUROC"]-r["validation"]["AUROC"])<1e-7
        return
    values["threshold"] = r["threshold"]
    temp = csv.with_suffix(".tmp")
    values.to_csv(temp,index=False)
    temp.replace(csv)
    e.save(directory/"outer_receipt.json",dict(sha256=e.sha(csv),checkpoint=r["checkpoint_sha256"]))


def run():
    configure()
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"runner.lock").open("a") as lock:
        e.fcntl.flock(lock,e.fcntl.LOCK_EX|e.fcntl.LOCK_NB)
        e.release()
        if not (RUN/"SMOKE_PASSED.json").exists():
            for v in P["variants"]:
                e.fit(TASK,v,0,2026,True)
                predict(v,0,2026,True)
            e.save(RUN/"SMOKE_PASSED.json",dict(variants=P["variants"],validation_only=True))
        for v in P["variants"]:
            for s in P["seeds"]:
                for f in P["folds"]:
                    e.fit(TASK,v,f,s)
                    check(v,f,s)
            e.save(RUN/(v+"_frozen.json"),dict(fits=15,release=e.verify_release()))
        e.save(RUN/"outer_gate.json",dict(fits=90,training_closed=True))
        for _,v,f,s in e.specs():
            predict(v,f,s)
        from report import summarize
        summarize()
        e.save(RUN/"COMPLETE.json",dict(fits=90,summary=e.sha(OUT/"results.json")))


if __name__ == "__main__":
    try:
        run()
    except Exception:
        e.save(RUN/"FAILED.json",dict(traceback=e.traceback.format_exc()))
        raise
