"""Local refinement experiment with frozen DINOv2 maps and the original segmenter."""
from seg_data import *
from tune import loss_fn, VIEWS
from torch import nn
from copy import deepcopy
import time
def block(a,b,k=3):
    return nn.Sequential(nn.Conv2d(a,b,k,padding=k//2,bias=False),nn.GroupNorm(8,b),nn.GELU())
class Refine(nn.Module):
    def __init__(self,channels=2304):
        super().__init__()
        self.proj=nn.Sequential(nn.Dropout2d(.12),block(channels,128,1),block(128,96))
        self.decode=nn.Sequential(block(96+3,64),block(64,32),nn.Conv2d(32,4,1),nn.PixelShuffle(2))
    def forward(self,features,rgb):
        h=self.proj(features)
        h=F.interpolate(h,scale_factor=2,mode='bilinear',align_corners=False)
        z=self.decode(torch.cat([h,rgb],1))
        return F.interpolate(z,size=(224,224),mode='bilinear',align_corners=False)

def read_maps(view,large=False):
    key="l" if large else "f"
    channels=2048 if large else 2304
    p=OUT/f'{key}448_{view}_restricted.pt'
    parts=[]
    for n in [0,1]:
        v=torch.load(p.with_suffix(f'.{n}.pt'),weights_only=True,mmap=True)
        assert v['sha']==source() and v['x'].shape==(522,32,32,channels)
        parts.append(v['x'])
    return torch.cat(parts)
class Tensors:
    def __init__(self,d,views,bank=None):
        self.d=d
        frame,_=data()
        idx=frame.set_index('image_id').index.get_indexer(d.frame.image_id)
        assert min(idx)>=0
        self.maps=bank if bank is not None else [read_maps(view).cuda() for view in range(views)]
        self.idx=torch.from_numpy(idx).cuda()
        self.rgb=F.interpolate(d.x,(64,64),mode='bilinear',align_corners=False)
    def batch(self,ix,view,op=0):
        dims=[dim for dim,flag in [(3,1),(2,2)] if view&flag]
        x=self.maps[view][self.idx[ix]].permute(0,3,1,2).to(torch.bfloat16)/24
        rgb=self.rgb[ix].flip(dims)
        y=self.d.y[ix].flip(dims)
        if op:
            augment=lambda a:a.rot90(op%4,(-2,-1)).flip([3] if op>=4 else [])
            x,rgb,y=map(augment,(x,rgb,y))
        return x.contiguous(memory_format=torch.channels_last),rgb,y,dims

@torch.no_grad()
def predict_head(net,val):
    net.eval()
    predictions=[]
    for view in range(len(val.maps)):
        out=[]
        for ix in torch.arange(len(val.d.x),device='cuda').split(24):
            x,rgb,y,dims=val.batch(ix,view)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                p=net(x,rgb)
            out.append(p.float().flip(dims).sigmoid())
        predictions.append(torch.cat(out))
    return torch.stack(predictions).mean(0)
def fit(fold,seed,views=2,epochs=18,bank=None,large=False):
    key='large' if large else 'head'
    if large:assert bank is not None
    start=time.time()
    setup(seed+100*fold)
    train=Tensors(Split(fold,'train'),views,bank)
    val=Tensors(Split(fold,'val'),views,bank)
    root=OUT/f'{key}{views}_s{seed}_f{fold}'
    root.mkdir(exist_ok=True)
    ref=model_for(fold,seed)
    anchor=predict(ref,val.d,VIEWS).sigmoid().mean(0)
    net=Refine(2048 if large else 2304).to('cuda',memory_format=torch.channels_last)
    ema=deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.01,fused=True)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00004)
    best=-1
    history=[]
    for epoch in range(epochs):
        net.train()
        for ix in torch.randperm(len(train.d.x),device='cuda').split(16):
            x,rgb,y,_=train.batch(ix,np.random.randint(views),np.random.randint(8))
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
        if epoch%3!=2 and epoch!=epochs-1:continue
        p=predict_head(ema,val)
        scores=[metric(anchor.lerp(p,w)>=.5,val.d.y).mean(0).tolist() for w in (0.,.25,.5,.75,1.)]
        row=dict(epoch=epoch+1,val=scores,seconds=round(time.time()-start,2))
        print(fold,seed,epoch+1,[[round(a,4) for a in pair] for pair in scores],row['seconds'],flush=True)
        history.append(row)
        if sum(scores[2])>best:
            best=sum(scores[2])
            torch.save(ema.state_dict(),root/'best.tmp')
            (root/'best.tmp').replace(root/'best.pt')
        save(root/'history.json',history)
    save(root/'ready.json',dict(digest=digest(root/'best.pt'),epochs=epochs))
if __name__=='__main__':fit(0,2026,int(sys.argv[1]))

