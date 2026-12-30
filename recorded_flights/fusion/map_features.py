"""Reduce frozen maps to foreground and context summaries, without reference positions."""
from pathlib import Path
import numpy as np
import pandas as pd
import argparse,hashlib
ROOT=Path(__file__).resolve().parent
COLS=['q10','q25','q50','q75','q90','mad','fg_mean','core','surround','scene','contrast','spread','map_rank']
def features(depth,mask):
    if not np.isfinite(depth).all():raise ValueError('Nonfinite map')
    y,x=np.nonzero(mask)
    if len(y)==0:return np.full(len(COLS),np.nan)
    w=mask[y,x].astype(float)
    z=depth[y,x].astype(float)
    order=z.argsort()
    p=(w[order].cumsum()-w[order]*.5)/w.sum()
    a,b,c,d,e=np.interp([.1,.25,.5,.75,.9],p,z[order])
    y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1
    hot=w>=max(1,.75*w.max())
    local=np.s_[max(0,y0-4):y1+4,max(0,x0-4):x1+4]
    surround=depth[local][mask[local]==0]
    scene=np.median(depth[::3,::3])
    s=float(np.median(surround)) if len(surround) else float(scene)
    return [a,b,c,d,e,np.median(abs(z-c)),np.average(z,weights=w),np.median(z[hot]),s,scene,
            (c-s)/(abs(c)+abs(s)+1e-6),(e-a)/(abs(c)+1e-6),np.mean(depth[::3,::3]<=c)]
def extract(path,maskfile,dest,limit=None):
    d=np.load(path,mmap_mode='r',allow_pickle=False)
    m=np.load(maskfile,mmap_mode='r',allow_pickle=False)
    n=limit or len(d)
    assert n<=len(m) and n<=len(d) and d.shape[1:]==m.shape[1:]==(108,192)
    vals=pd.DataFrame([features(x,y) for x,y in zip(d[:n],m[:n])],columns=COLS)
    print(path.name,len(vals),'missing masks',vals.q50.isna().sum(),'median range',vals.q50.min(),vals.q50.max(),flush=True)
    dest.parent.mkdir(parents=True,exist_ok=True)
    vals.to_csv(dest,index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('names',nargs='+')
    ap.add_argument('--n',type=int)
    args=ap.parse_args()
    for k in args.names:
        path=ROOT/'internal/maps'/(k+'.npy')
        n=args.n or len(np.load(path,mmap_mode='r'))
        extract(path,ROOT/'internal/input'/('core_masks.npy' if n<=650 else 'masks.npy'),ROOT/'descriptors'/(k+'.csv.gz'),n)

