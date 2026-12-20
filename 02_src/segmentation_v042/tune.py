"""Fine tune the original segmentation path on the training split only."""
from seg_data import *
import math,time
from copy import deepcopy

VIEWS=[(224,h,v) for v in [False,True] for h in [False,True]]
def augment(d,ix):
    n=len(ix)
    rnd=lambda *dims:torch.rand(n,*dims,device='cuda')*2-1
    theta=rnd()*math.pi
    co,si=theta.cos(),theta.sin()
    scale=torch.exp(.26*rnd())
    flip=rnd().sign()
    matrix=torch.stack([co*scale*flip,si*scale,.105*rnd(),-si*scale*flip,co*scale,.105*rnd()],1).reshape(n,2,3)
    grid=F.affine_grid(matrix,[n,3,224,224],align_corners=False)
    rgb=F.grid_sample(torch.cat((d.x[ix],d.c[ix]),1),grid,align_corners=False)
    rgb=rgb*(1+.18*rnd(1,1,1))+.27*rnd(1,1,1)+.11*rnd(6,1,1)
    x,c=rgb.chunk(2,dim=1)
    y=F.grid_sample(d.y[ix],grid,align_corners=False,mode='nearest')
    return x.contiguous(memory_format=torch.channels_last),c.contiguous(memory_format=torch.channels_last),y
def loss_fn(z,y):
    z=z.float()
    p=z.sigmoid()
    tp=(p*y).sum((1,2,3))
    s=p.sum((1,2,3))+y.sum((1,2,3))
    iou=(tp+1)/(s-tp+1)
    dice=(2*tp+1)/(s+1)
    ce=F.binary_cross_entropy_with_logits(z,y,reduction='none').mean((1,2,3))
    return (ce+.5*(1-iou)+.5*(1-dice)).mean()

def train(fold,seed,epochs=18):
    setup(seed+100*fold)
    train=Split(fold,'train')
    val=Split(fold,'val')
    net=model_for(fold,seed)
    ema=deepcopy(net).eval().requires_grad_(False)
    groups=[[],[]]
    for name,param in net.named_parameters():
        groups[int(not name.startswith(('core.stem','core.layer')))].append(param)
    opt=torch.optim.AdamW([dict(params=g,lr=lr) for g,lr in zip(groups,[2e-5,1.5e-4])],weight_decay=.001,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=3e-6)
    best=-1
    base=OUT/f'strong_s{seed}_f{fold}'
    base.mkdir(exist_ok=True)
    history=[]
    start=time.time()
    for ep in range(epochs):
        net.train()
        for n,m in net.named_modules():
            if n.startswith(('core.stem','core.layer')) and isinstance(m,torch.nn.BatchNorm2d):m.eval()
        for ix in torch.randperm(len(train.x),device='cuda').split(12):
            x,c,y=augment(train,ix)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                pred=net(x,enabled=True,companion_images=c,has_companion=train.ok[ix])
            loss=loss_fn(pred['mask_logits'],y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),[p.detach() for p in net.parameters()],.025)
                for a,b in zip(ema.buffers(),net.buffers()):
                    if a.is_floating_point():a.lerp_(b,.025)
        sched.step()
        if ep%3!=2 and ep!=epochs-1:continue
        p=predict(ema,val,VIEWS).sigmoid().mean(0)
        score=metric(p>=.5,val.y).mean(0).tolist()
        row=dict(epoch=ep+1,val=score,seconds=round(time.time()-start,2))
        history.append(row)
        print(seed,fold,row,flush=True)
        if sum(score)>best:
            best=sum(score)
            torch.save(ema.state_dict(),base/'best.tmp')
            (base/'best.tmp').replace(base/'best.pt')
        save(base/'history.json',history)
    save(base/'ready.json',dict(digest=digest(base/'best.pt'),epochs=epochs))

if __name__=='__main__':
    train(0,2026)

