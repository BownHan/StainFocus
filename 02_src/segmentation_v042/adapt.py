"""Fixed full-development refit of the two ResNet34 arms. Keep the paired augmentation stream identical."""
from refit import *
from tune import augment
def adapt(fold,seed,arm):
    rng=seed+100*fold
    setup(rng)
    dev=development(fold)
    net=model_for(fold,seed,arm)
    enabled=arm=='full'
    if not enabled:net.structure.requires_grad_(False)
    ema=deepcopy(net).eval().requires_grad_(False)
    groups=[[],[]]
    for name,param in net.named_parameters():
        if param.requires_grad:groups[int(not name.startswith(('core.stem','core.layer')))].append(param)
    opt=torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,[1.5e-5,1.2e-4])],weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,3,eta_min=2e-6)
    net.train()
    for name,m in net.named_modules():
        if name.startswith(('core.stem','core.layer')) and isinstance(m,torch.nn.BatchNorm2d):m.eval()
    torch.manual_seed(rng)
    torch.cuda.manual_seed_all(rng)
    stamp=hashlib.sha256()
    for ep in range(3):
        for ix in torch.randperm(len(dev.x),device='cuda').split(16):
            x,c,y=augment(dev,ix)
            stamp.update(ix.cpu().numpy().tobytes())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x,enabled=enabled,companion_images=c,has_companion=dev.ok[ix])['mask_logits']
            loss=loss_fn(z,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.028)
                for a,b in zip(ema.buffers(),net.buffers()):
                    if a.is_floating_point():a.lerp_(b,.028)
        sched.step()
    return ema,stamp.hexdigest()
def both():
    dest=OUT/'adapt'
    dest.mkdir(exist_ok=True)
    guard=open(dest/'lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save(dest/'run.json',dict(epochs=3,seeds=SEEDS,folds=list(range(5)),weights=[.5,.25,.25],threshold=.5,
             lr=[1.5e-5,1.2e-4],ema=.028,script=digest(__file__),head=digest(SRC/'refit.py'),data=source()))
    for seed in SEEDS:
        for fold in range(5):
            stamps=[]
            for arm in ['full','core']:
                path=dest/f'{arm}_{seed}_{fold}.pt'
                pred=location('adapt',arm,seed,fold)
                receipt=path.with_suffix('.json')
                if receipt.exists():
                    row=json.loads(receipt.read_text())
                    assert row['script']==digest(__file__) and row['weights']==digest(path) and row['prediction']==digest(pred)
                    stamps.append(row['order'])
                    continue
                now=time.time()
                net,order=adapt(fold,seed,arm)
                torch.save(net.state_dict(),path)
                d=Split(fold,'outer')
                prob=predict(net,d,VIEWS,arm=='full').sigmoid().mean(0)
                write(pred,prob,d)
                save(receipt,dict(weights=digest(path),order=order,prediction=digest(pred),script=digest(__file__)))
                stamps.append(order)
                print(arm,seed,fold,round(time.time()-now,2),flush=True)
                del net,d,prob
                gc.collect()
            assert len(set(stamps))==1
    print('ADAPT_COMPLETE',flush=True)
if __name__=='__main__':both()
