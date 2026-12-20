"""Fixed-duration refit after development. No outer fold in training or checkpoint selection."""
from refine import *
from scoring import SEEDS
from cache_predictions import write,location
import gc,fcntl,hashlib
def development(fold):
    d=Split(fold,'train')
    val=Split(fold,'val')
    n=len(d.x)
    d.other=torch.cat((d.other,torch.where(val.ok,val.other+n,val.other)))
    for k in ['x','c','ok','y','phase']:
        setattr(d,k,torch.cat([getattr(d,k),getattr(val,k)]))
    import pandas as pd
    d.frame=pd.concat([d.frame,val.frame],ignore_index=True)
    assert len(d.x)==len(d.frame)==d.frame.image_id.nunique()
    assert set(d.frame.fold)==set(range(5))-{fold}
    assert torch.equal(d.c[d.ok],d.x[d.other[d.ok]])
    frame,_=data()
    assert not set(d.frame.identity_key)&set(frame[frame.fold==fold].identity_key)
    return d
def fit4(fold,seed,bank,large):
    setup(seed+100*fold)
    train=Tensors(development(fold),4,bank)
    net=Refine(2048 if large else 2304).to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,15,eta_min=.00004)
    for epoch in range(15):
        net.train()
        for ix in torch.randperm(len(train.d.x),device='cuda').split(16):
            x,rgb,y,_=train.batch(ix,np.random.randint(4),np.random.randint(8))
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                z=net(x,rgb)
            loss=loss_fn(z,y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.06)
        sched.step()
    return ema
def run():
    dest=OUT/'refit'
    dest.mkdir(exist_ok=True)
    guard=open(dest/'lock','a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    config=dict(epochs=15,seeds=SEEDS,folds=list(range(5)),weights=[.5,.25,.25],threshold=.5,
                training='all non-test groups, frozen encoders',script=digest(__file__),data=source())
    save(dest/'run.json',config)
    setup(2026)
    for large,name in [(False,'head'),(True,'large')]:
        bank=[read_maps(i,large).cuda() for i in range(4)]
        for seed in SEEDS:
            for fold in range(5):
                now=time.time()
                path=dest/f'{name}_{seed}_{fold}.pt'
                pred=location('refit',name,seed,fold)
                if pred.exists() and path.with_suffix('.json').exists():
                    receipt=json.loads(path.with_suffix('.json').read_text())
                    assert receipt['script']==digest(__file__) and receipt['weights']==digest(path)
                    assert receipt['prediction']==digest(pred)
                    continue
                net=fit4(fold,seed,bank,large)
                torch.save(net.state_dict(),path)
                d=Split(fold,'outer')
                result=predict_head(net,Tensors(d,4,bank))
                write(pred,result,d)
                save(path.with_suffix('.json'),dict(weights=digest(path),prediction=digest(pred),script=digest(__file__)))
                print(name,seed,fold,round(time.time()-now,1),flush=True)
                del d,net,result
                gc.collect()
        del bank
        torch.cuda.empty_cache()
    print('REFIT_COMPLETE',flush=True)
if __name__=='__main__':run()
