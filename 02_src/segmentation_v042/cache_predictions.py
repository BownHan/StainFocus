"""Cache original and refinement probabilities per split, seed, fold and architecture."""
from refine import *
from scoring import SEEDS
import gc

def location(stage,name,seed,fold):
    return OUT/stage/f'{name}_{seed}_{fold}_restricted.pt'
def restore(root,big):
    assert digest(root/'best.pt')==json.loads((root/'ready.json').read_text())['digest']
    net=Refine(2048 if big else 2304).cuda()
    net.load_state_dict(torch.load(root/'best.pt',map_location='cpu',weights_only=True))
    return net.eval()
def write(p,x,d):
    assert torch.isfinite(x).all()
    torch.save(dict(prob=x.cpu(),ids=d.frame.image_id.tolist(),sha=source()),p.with_suffix('.tmp'))
    p.with_suffix('.tmp').replace(p)
def read(stage,name,seed,fold,d):
    v=torch.load(location(stage,name,seed,fold),weights_only=True)
    assert v['ids']==d.frame.image_id.tolist() and v['sha']==source()
    return v['prob'].cuda()

def cache(stage,names=('core','full','head','large'),seeds=SEEDS):
    (OUT/stage).mkdir(exist_ok=True)
    if stage=='outer':assert (OUT/'frozen.json').exists()
    setup(2026)
    for name in names:
        if all(location(stage,name,s,f).exists() for s in seeds for f in range(5)):continue
        big=name=='large'
        bank=None if name in ('core','full') else [read_maps(v,big).cuda() for v in range(4)]
        for fold in range(5):
            d=Split(fold,stage)
            t=Tensors(d,4,bank) if bank is not None else None
            for seed in seeds:
                p=location(stage,name,seed,fold)
                if p.exists():continue
                if t is None:
                    net=model_for(fold,seed,name)
                    score=predict(net,d,VIEWS,name=='full').sigmoid().mean(0)
                else:
                    net=restore(OUT/f'{name}4_s{seed}_f{fold}',big)
                    score=predict_head(net,t)
                write(p,score,d)
                del net,score
            print('cached',stage,name,fold,flush=True)
            del t,d
        del bank
        gc.collect()
        torch.cuda.empty_cache()
if __name__=='__main__':cache('val',tuple(sys.argv[1:]) or ('core','full','head','large'))

