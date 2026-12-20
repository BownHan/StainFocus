"""Label-free, per-image frozen features. Never fit preprocessing across folds."""
from seg_data import *
import timm,time
def image(row):
    with Image.open(row.cache_image_path) as f:
        return np.asarray(f.convert('RGB'))
@torch.no_grad()
def extract(size=448,large=False):
    name='large' if large else 'base'
    checkpoint=OUT/('large.pth' if large else 'verified.pth')
    key='l' if large else 'f'
    layers=[11,20] if large else [5,9,11]
    hidden=1024 if large else 768
    model_sha=digest(checkpoint)
    setup(2026)
    net=timm.create_model(f'vit_{name}_patch14_dinov2',pretrained=False,num_classes=0,dynamic_img_size=True)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    weights.pop('mask_token',None)
    net.load_state_dict(weights,strict=True)
    net.eval().requires_grad_(False).cuda()
    frame,_=data()
    with ThreadPoolExecutor(6) as pool:
        a=np.stack(list(pool.map(image,frame.itertuples())))
    x=torch.from_numpy(a).cuda().float()/255
    x=((x-x.new_tensor([.485,.456,.406]))/x.new_tensor([.229,.224,.225])).permute(0,3,1,2)
    start=time.time()
    for view in (0,1,2,3):
        path=OUT/f'{key}{size}_{view}_restricted.pt'
        if path.with_suffix('.done').exists():continue
        maps=[]
        for i,batch in enumerate(x.split(10)):
            batch=batch.flip([dim for dim,bit in [(3,1),(2,2)] if view&bit])
            batch=F.interpolate(batch,size=(size,size),mode='bicubic',align_corners=False)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                feats=net.forward_intermediates(batch,indices=layers,norm=False,intermediates_only=True)
            maps.append(torch.cat([F.layer_norm(t.permute(0,2,3,1).float(),(hidden,)) for t in feats],-1).mul_(24).clamp_(-127,127).round_().to(torch.int8).cpu())
            if i%25==0:print('view',view,'batch',i,round(time.time()-start,1),flush=True)
        values=torch.cat(maps)
        for n,part in enumerate(values.chunk(2)):
            dest=path.with_suffix(f'.{n}.pt')
            torch.save(dict(x=part.clone(),sha=source(),model=model_sha),dest.with_suffix('.tmp'))
            dest.with_suffix('.tmp').replace(dest)
            assert torch.load(dest,mmap=True,weights_only=True)['x'].equal(part)
        path.with_suffix('.done').touch()
        print('complete',view,values.shape,flush=True)
        del values,maps
if __name__=='__main__':extract(large='--large' in sys.argv)

