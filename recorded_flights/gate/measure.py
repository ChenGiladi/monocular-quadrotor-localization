"""Measure all retained masks again with independent donor backgrounds."""
from pathlib import Path
import sys,math,hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import cv2,numpy as np,pandas as pd
B=Path(__file__).resolve().parent
ROOT=B.parent
sys.path[:0]=[str(ROOT/'ends'),str(ROOT)]
from extract import segment
from contour import describe
import trial
from check_sequences import project
cv2.setNumThreads(1)
K=['air','seq','idx']
@lru_cache(None)
def plate(air,session):
    m=cv2.imread(str(B/'mav/internal'/f'bg_{air}_{session}.png'))
    assert m is not None and m.shape==(1080,1920,3)
    return m
def sensor(image,bg,lo,hi):
    z=segment(image[:,lo:hi].copy(),bg[:,lo:hi].copy(),lo)
    if z is None:return dict(returned=0)
    mask,x,y,side=z
    h,w=mask.shape
    clear=min(x-lo,hi-x-w,y,1080-y-h)>5
    return dict(returned=1,u=x+(w-1)*.5,v=y+(h-1)*.5,w=w,h=h,side=side,clear=int(clear),**describe(mask,side))
def evaluate(job):
    role,r,where,pos,quat=job
    file=where/'internal/raw'/r.air/'JPEGImages'/r.file
    buf=file.read_bytes()
    assert hashlib.sha256(buf).hexdigest()==r.sha256
    im=cv2.imdecode(np.frombuffer(buf,'uint8'),cv2.IMREAD_COLOR)
    assert im.shape==(1080,1920,3)
    bg=plate(r.air,r.seq[:2])
    b=sensor(im,bg,0,1920)
    ref=trial.optical(r.air,pos,quat)
    uv=project(r.air,pos[None],quat[None])[0,1:]
    cross=int(np.any((uv<0)|(uv>=[1920,1080])))
    if hasattr(r,'cross'):assert int(r.cross)==cross
    if role=='test':
        assert max(abs(ref-[r.ref_x,r.ref_y,r.ref_z]))<1e-6
    pix=cv2.projectPoints(ref.reshape(1,3),np.zeros(3),np.zeros(3),trial.K,trial.D)[0].reshape(2)
    head=dict(role=role,air=r.air,seq=r.seq,idx=int(r.idx),uniform=int(r.uniform),cross=cross,
        ref_x=ref[0],ref_y=ref[1],ref_z=ref[2],ref_u=pix[0],ref_v=pix[1])
    out=[dict(**head,keep='both',fraction=1.,**b)]
    if int(r.uniform) and not cross and b.get('clear',0):
        x=round(b['u']-(b['w']-1)/2)
        for f in [.75,.50,.25]:
            m=math.ceil(f*b['w'])
            for tag,lo,hi in [('left',0,x+m),('right',x+b['w']-m,1920)]:
                out.append(dict(**head,keep=tag,fraction=f,**sensor(im,bg,lo,hi)))
    return out
def run():
    poses=trial.read_archive()
    jobs=[]
    fit=set();test=set()
    donors=pd.read_csv(B/'mav/donors.csv')
    checks=set(donors.sha256)
    donor=set(zip(donors.air,donors.seq))
    for role,manifest,root in [('fit','follow.csv','rgb'),('fit','height/mavfresh/fresh.csv','height/mavfresh'),('test','gate/mav/manifest.csv','gate/mav')]:
        for r in pd.read_csv(ROOT/manifest).itertuples():
            key=r.air,r.seq
            assert r.sha256 not in checks
            checks.add(r.sha256)
            (fit if role=='fit' else test).add(key)
            t=poses[key]
            jobs.append((role,r,ROOT/root,np.array(t['pos'][r.idx]),np.array(t['quat'][r.idx])))
    assert len(fit)==46 and len(test)==41
    assert not (fit & test or fit & donor or donor & test)
    rows=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,o in enumerate(pool.map(evaluate,jobs)):
            rows+=o
            if i%150==0:print('images',i,len(rows),flush=True)
    g=pd.DataFrame(rows)
    assert not g.duplicated(K+['fraction','keep']).any()
    print(g.groupby(['role','cross','fraction']).returned.agg(['size','sum']))
    g.to_csv(B/'measured.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':run()

