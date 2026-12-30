"""Rebuild registered endpoint targets and crop-only measurements using MAV6D photographs."""
import sys,hashlib,math,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
import cv2
from contour import describe,lost

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import trial as m
C={'first':('extended.csv','outputs/trial.csv','rgb'),
   'more':('follow.csv','outputs/follow_trial.csv','rgb'),
   'later':('height/mavfresh/fresh.csv','height/mavfresh/fresh_trial.csv','height/mavfresh'),
   'unused':('ends/new/manifest.csv','ends/new/trial.csv','ends/new')}
ID=['air','seq','idx']
@lru_cache(None)
def bg(air,session):
    sub='height/mavfresh' if air=='mavic2' and session in ('01','02') else 'rgb'
    b=cv2.imread(str(ROOT/sub/'internal'/f'bg_{air}_{session}.png'))
    assert b.shape==(1080,1920,3)
    return b

def segment(im,base,offset):
    a=cv2.absdiff(cv2.GaussianBlur(im,(5,5),0),cv2.GaussianBlur(base,(5,5),0))
    bw=(cv2.max(cv2.max(a[:,:,0],a[:,:,1]),a[:,:,2])>35).astype(np.uint8)
    bw=cv2.morphologyEx(bw,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    bw=cv2.morphologyEx(bw,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    n,l,s,_=cv2.connectedComponentsWithStats(bw,connectivity=8)
    if n<2:return None
    i=1+s[1:,4].argmax()
    x,y,w,h,num=map(int,s[i])
    if num<5:return None
    return (l[y:y+h,x:x+w]==i,x+offset,y,int(im.shape[1]-x-w<=5)-int(x<=5))

def runone(job):
    air,seq,i,sub,fn,sha,rows=job
    raw=(ROOT/sub/'internal/raw'/air/'JPEGImages'/fn).read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sha
    im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
    back=bg(air,seq[:2])
    out=[]
    for r in sorted(rows,key=lambda r:-r.fraction):
        lo,hi=0,im.shape[1]
        if r.fraction<1:
            w=math.ceil(full[0].shape[1]*r.fraction)
            if r.keep=='left':hi=full[1]+w
            elif r.keep=='right':lo=full[1]+full[0].shape[1]-w
            else:raise ValueError(r.keep)
        cur=segment(im[:,lo:hi].copy(),back[:,lo:hi].copy(),lo)
        assert bool(cur)==r.returned
        d=dict(air=air,seq=seq,idx=i,fraction=r.fraction,keep=r.keep,returned=r.returned)
        out.append(d)
        if not cur:continue
        mask,x,y,side=cur
        h,w=mask.shape
        assert (x+(w-1)/2,y+(h-1)/2,w,h,side)==(r.u,r.v,r.w,r.h,r.side)
        if r.fraction==1:full=cur
        d.update(u=r.u,v=r.v,w=w,h=h,side=side,depth=r.depth)
        d.update(describe(mask,side))
        d.update(lost(*full[:3],*cur[:3]))
        if r.fraction==1:assert not d['either']
        # Sensitivity to alternative tolerances. Never passed to a predictor.
        for tag,k in [('one',1),('ten',math.ceil(.10*full[0].shape[0]))]:
            d[tag]=int(not(overlap(full,cur,k,False) and overlap(full,cur,k,True)))
    return out

def overlap(a,b,k,bottom):
    ma,x,y,_=a
    mb,u,v,_=b
    s=y+ma.shape[0]-k if bottom else y
    j=np.s_[max(s,v):min(s+k,v+mb.shape[0]),max(x,u):min(x+ma.shape[1],u+mb.shape[1])]
    if any(g.start>=g.stop for g in j):return False
    def take(m,x,y):
        return m[j[0].start-y:j[0].stop-y,j[1].start-x:j[1].stop-x]
    return np.any(take(ma,x,y)&take(mb,u,v))

def extract(key):
    a,t,sub=C[key]
    src=pd.read_csv(ROOT/a).set_index(ID)
    assert src.index.is_unique
    data=pd.read_csv(ROOT/t)
    jobs=[]
    for (air,seq,i),g in data.groupby(ID):
        if len(g)==1:continue
        assert len(g)==7
        r=src.loc[(air,seq,i)]
        jobs.append((air,seq,i,sub,r.file,r.sha256,list(g.itertuples())))
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j,block in enumerate(pool.map(runone,jobs),1):
            rows+=block
            if j%100==0:print(key,j,flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==7*len(jobs)
    print(key,len(jobs),df.returned.sum(),df.groupby('fraction').either.mean(),flush=True)
    df.to_csv(HERE/(key+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('groups',nargs='*')
    for a in ap.parse_args().groups or list(C):extract(a)

