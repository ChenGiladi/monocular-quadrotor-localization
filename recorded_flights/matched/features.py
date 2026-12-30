"""Cache the selected YOLOv5-6D head inputs. Run after preparing MAV6D images and official checkpoints."""
from pathlib import Path
import sys, hashlib, itertools, time, argparse
import cv2, numpy as np, pandas as pd, torch
D=Path(__file__).resolve().parent
R=D.parent
sys.path[:0]=[str(R/'ends/pnp'),str(R/'ends'),str(R)]
import network
import trial as t
from check_sequences import project
from extract import C
from concurrent.futures import ThreadPoolExecutor
C=dict(C,natural=C['first'],session=('matched/session/manifest.csv','matched/session/trial.csv','matched/session'))
ID=['air','seq','idx']
KEY=ID+['fraction','keep']
torch.set_num_threads(2)
torch.backends.cudnn.allow_tf32=False
cv2.setNumThreads(1)
def make_model(air,device):
    trunk=network.read(air)._modules['model']._modules
    layers=list(trunk.values())
    last=layers[-1]
    graph=[(m.f,network.build(m,device)) for m in layers[:-1]]
    stages=last._modules['m']._modules
    heads=[];prefix=[]
    for name,layer in list(stages.items()):
        stages_list=list(layer._modules.values()) if type(layer).__name__=='Sequential' else [layer]
        heads.append(stages_list[-1])
        prefix.append([network.build(op,device) for op in stages_list[:-1]])
        stages[name]=heads[-1]
    decode=network.build(last,device)
    assert all(h.kernel_size==(1,1) for h in heads)
    def step(b):
        values=[b]
        for link,op in graph:
            x=values[-1] if link==-1 else [values[-1] if i==-1 else values[i+1] for i in link]
            values.append(op(x))
        xs=[values[-1] if j==-1 else values[j+1] for j in last.f]
        for j,pre in enumerate(prefix):
            for op in pre:xs[j]=op(xs[j])
        outs=decode(xs)
        conf=outs[...,18]*outs[...,19]
        for k,(p,c) in enumerate(zip(outs,conf)):
            ix=torch.where(c>.01)[0]
            if not len(ix):yield -1,-1,0.,np.full(16,np.nan),np.zeros(1,dtype='f');continue
            z=int(ix[c[ix].argsort(descending=True)[0]] if len(ix)>10 else ix[0])
            score=float(c[z])
            uv=p[z,2:18].detach().cpu().numpy()
            for j,f in enumerate(xs):
                n=f.shape[-1]
                if z<3*n*n:
                    anchor,rem=divmod(z,n*n)
                    row,col=divmod(rem,n)
                    vec=f[k,:,row,col].cpu()
                    head=heads[j]
                    sl=slice(anchor*20+2,anchor*20+18)
                    wt=head._parameters['weight'][sl,:,0,0].float()
                    bi=head._parameters['bias'][sl].float()
                    decoded=(2*(wt@vec+bi)-.5+torch.tensor([col,row]*8))*(8<<j)
                    # Reapply the actual 1x1 corner weights at the selected neuron.
                    assert np.max(abs(decoded.numpy()-uv))<.1
                    yield j,anchor,score,uv,vec.numpy()
                    break
                z-=3*n*n
    return step
def tensorize(img,lo,hi,scale=1.,region=None):
    h,w=img.shape[:2]
    orig=np.full_like(img,114)
    x0,y0,x1,y1=region or (0,0,w,h)
    x0=max(x0,lo);x1=min(x1,hi)
    if x0<x1:orig[y0:y1,x0:x1]=img[y0:y1,x0:x1]
    ratio=640/max(w,h)
    nx,ny=round(w*ratio),round(h*ratio)
    dx,dy=(640-nx)//2,(640-ny)//2
    out=np.full((640,640,3),114,np.uint8)
    out[dy:dy+ny,dx:dx+nx]=cv2.resize(orig,(nx,ny),interpolation=cv2.INTER_LINEAR)[:,:,::-1]
    return out
def prepare(args):
    key,air,seq,i,fn,sha,width,u,uv,ref=args
    data=fn.read_bytes()
    assert hashlib.sha256(data).hexdigest()==sha
    im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    assert im.shape==(1080,1920,3)
    x=int(round(u-(width-1)/2))
    items=[]
    for f in ((1.,) if key=='natural' else (1.,.5,.75,.25)):
        m=int(np.ceil(f*width))
        for lo,hi,side in ([(0,1920,'both')] if f==1 else [(0,x+m,'left'),(x+width-m,1920,'right')]):
            items.append((dict(group=key,air=air,seq=seq,idx=i,fraction=f,keep=side,lo=lo,hi=hi,
                  ref_x=ref[0],ref_y=ref[1],ref_z=ref[2]),tensorize(im,lo,hi),uv))
    return items
def work(key,air,lookup):
    src,tr,imagebase=C[key]
    meta=pd.read_csv(R/src).set_index(ID)
    df=pd.read_csv(R/tr)
    idx=df[df.cross==1 if key=='natural' else df.fraction<1][ID].drop_duplicates()
    full=df[(df.air==air)&(df.fraction==1)].merge(idx,on=ID,validate='one_to_one')
    for r in full.sort_values(ID).itertuples():
        v=lookup[air,r.seq]
        i=int(r.idx)
        xyz=np.asarray(v['pos'][i])
        quat=np.asarray(v['quat'][i])
        uv=project(air,xyz[None],quat[None])[0,1:,:]
        center=t.optical(air,xyz,quat)
        assert abs(center[2]-r.ref_z)<.000001
        row=meta.loc[(air,r.seq,i)]
        yield key,air,r.seq,i,R/imagebase/'internal/raw'/air/'JPEGImages'/row.file,row.sha256,int(r.w),float(r.u),uv.reshape(-1),center

@torch.inference_mode()
def cache(groups,air,model,lookup,batch):
    for key in groups:
        dest=D/'internal'/(air+'_'+key+'.npz')
        if dest.exists():continue
        raw=list(work(key,air,lookup))
        if not raw:continue
        rows=[];X=[];P=[];T=[]
        started=time.time()
        print('starting',air,key,len(raw),flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for offset in range(0,len(raw),12):
                items=[item for block in pool.map(prepare,raw[offset:offset+12]) for item in block]
                for start in range(0,len(items),batch):
                    pack=items[start:start+batch]
                    x=torch.from_numpy(np.stack([q[1] for q in pack])).to(device).permute(0,3,1,2).contiguous().float()/255
                    for (info,_,target),(scale,anchor,confidence,uv,vec) in zip(pack,model(x)):
                        rows.append(dict(info,scale=scale,anchor=anchor,confidence=confidence,nfeat=len(vec)))
                        X.append(vec.copy())
                        P.append(uv.copy())
                        T.append(target.copy())
                if offset%60==0:print(key,len(rows),round(time.time()-started,2),'s',flush=True)
        save(dest,X,P,T,rows)
def save(dest,X,P,T,rows):
    features=np.zeros((len(rows),max(map(len,X))),np.float32)
    for k,row in enumerate(X):features[k,:len(row)]=row
    df=pd.DataFrame(rows)
    df.to_csv(dest.with_suffix('.csv'),index=False)
    np.savez(dest,x=features,uv=np.array(P),target=np.array(T))
    print(dest.name,len(rows),df.groupby(['scale','anchor']).size().to_dict(),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='+')
    ap.add_argument('--batch',type=int,default=4)
    args=ap.parse_args()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,torch.__version__,flush=True)
    (D/'internal').mkdir(exist_ok=True)
    lookup=t.read_archive()
    for air in ['mavic2','phantom4']:
        net=make_model(air,device)
        cache(args.groups,air,net,lookup,args.batch)
        del net
        torch.cuda.empty_cache()

