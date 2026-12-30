"""DPJAIT R01_D2, single designated target per sampled frame. No predictor is used to select the panel."""
import csv
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import ezc3d

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT/'ends'))
from contour import describe

SRC=BASE/'internal/data/Real_Data/R01_D2'
FRAMES=BASE/'internal/frames'
W,H=1924,1082
FRACTIONS=(1.,.75,.50,.25)
N=1866
IDS=((2*np.arange(32)+1)*N//64).tolist()
BG=np.linspace(0,N-1,15).astype(int).tolist()
assert not set(IDS)&set(BG)
cv2.setNumThreads(1)


def table(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def measure(frame,bg,lo,hi,y0,y1):
    # As in the earlier DPJAIT pixel diagnostic, form the support after cropping.
    crop=frame[y0:y1,lo:hi]
    delta=cv2.absdiff(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),bg[y0:y1,lo:hi])
    mask=cv2.morphologyEx((delta>=22).astype(np.uint8),cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
    v,u=np.nonzero(mask)
    if len(u)<48:return None
    l,r=np.percentile(u,[1,99])
    t,b=np.percentile(v,[1,99])
    if min(r-l+1,b-t+1)<5:return None
    shape=mask[math.ceil(t):math.floor(b)+1,math.ceil(l):math.floor(r)+1]
    if not shape.any():return None
    return dict(u=lo+(l+r)/2,v=y0+(t+b)/2,w=r-l+1,h=b-t+1),shape


def boxes(cam):
    with (SRC/'dl_data'/(cam+'.csv')).open() as fp:
        lines=list(csv.reader(fp))
    out={}
    for r in lines:
        idx=int(r[0])
        assert idx not in out
        det=np.array([float(x) for x in r[1:] if x.strip()]).reshape(-1,7)
        assert np.all(det[:,:4]==det[:,:4].astype(int))
        out[idx]=sorted(det,key=lambda row:-row[-1])
    return out


def inside(q,x0,y0,x1,y1):
    return np.flatnonzero((q[:,0]>=x0)&(q[:,0]<x1)&(q[:,1]>=y0)&(q[:,1]<y1))


def choose(dets,xy):
    """Only the provided original windows and reference projections resolve identities."""
    reasons=[]
    for j,d in enumerate(dets):
        x,y,w,h=d[:4].astype(int).tolist()
        if min(x,y,w,h)<=0 or x+w>=W or y+h>=H:
            reasons.append('border');continue
        a,b=max(0,x-24),max(0,y-24)
        c,e=min(W,x+w+24),min(H,y+h+24)
        k=inside(xy,x,y,x+w,y+h)
        if len(k)!=1 or len(inside(xy,a,b,c,e))!=1:
            reasons.append('projection');continue
        if any(u<c and u+dw>a and v<e and v+dh>b for l,(u,v,dw,dh,*_) in enumerate(dets) if l!=j):
            reasons.append('second_box');continue
        return (int(k[0]),j,x,y,w,h,a,b,c,e),','.join(reasons)
    return None,','.join(reasons) if reasons else 'no_detection'


def background(path):
    clip=cv2.VideoCapture(str(path))
    assert tuple(clip.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT))==(W,H,25,N)
    frames=[]
    for i in BG:
        assert clip.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,im=clip.read()
        assert ok
        frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    clip.release()
    return np.median(np.stack(frames),axis=0).astype(np.uint8)


def positions():
    rec=ezc3d.c3d(str(SRC/'R01_D2.c3d'))
    hd=rec['header']['points']
    assert hd['frame_rate']==100 and hd['first_frame']==0 and rec['parameters']['POINT']['UNITS']['value']==['mm']
    labels=rec['parameters']['POINT']['LABELS']['value']
    assert [x.split(':')[0] for x in labels]==['DronV2']*4+['Dron1']*5
    raw=rec['data']['points'][:3].transpose(2,1,0)[::4]*.001
    valid=(rec['data']['meta_points']['residuals'][0].T[::4]>=0).all(axis=1)&np.isfinite(raw).all(axis=(1,2))
    assert raw.shape==(N,9,3)
    return np.stack([raw[:,:4].mean(1),raw[:,4:].mean(1)],axis=1),valid


def run():
    FRAMES.mkdir(exist_ok=True,parents=True)
    world,valid=positions()
    manifest=[]
    log=[]
    for v in np.loadtxt(SRC/'cameras_calibration.csv',delimiter=';',skiprows=1):
        cam=str(int(v[0]))
        dets=boxes(cam)
        K=np.array([[v[7],0,v[8]],[0,v[7],v[9]],[0,0,1.]])
        D=np.r_[v[10:],0.]
        pos=world@cv2.Rodrigues(v[4:7])[0].T+.001*v[1:4]
        path=SRC/(cam+'.avi')
        bg=background(path)
        clip=cv2.VideoCapture(str(path))
        for i in range(IDS[-1]+1):
            assert clip.grab()
            if i not in IDS:continue
            candidates=dets.get(i,[])
            audit=dict(seq=cam,idx=i,detections=len(candidates))
            log.append(audit)
            if not valid[i] or not np.all(pos[i,:,2]>0):
                audit['status']='invalid_reference'
                continue
            xy=cv2.projectPoints(pos[i],np.zeros(3),np.zeros(3),K,D)[0][:,0]
            match,audit['reasons']=choose(candidates,xy)
            if match is None:
                audit['status']='no_isolated_box'
                continue
            k,j,x,y,w,h,x0,y0,x1,y1=match
            target=['DronV2','Dron1'][k]
            audit.update(status='accepted',target=target,rank=j+1,conf=candidates[j][-1],
                         gap_px=np.linalg.norm(xy[k]-[x+.5*w,y+.5*h]))
            ok,im=clip.retrieve()
            assert ok and im.shape==(H,W,3)
            assert cv2.imwrite(str(FRAMES/f'{cam}_{i}.png'),im,[cv2.IMWRITE_PNG_COMPRESSION,1])
            for f in FRACTIONS:
                for keep in (['both'] if f==1. else ['left','right']):
                    side={'both':0,'right':-1,'left':1}[keep]
                    lo=x+w-math.ceil(f*w) if keep=='right' else x0
                    hi=x+math.ceil(f*w) if keep=='left' else x1
                    row=dict(air='mavic2',seq=cam,idx=i,fraction=f,keep=keep,lo=lo,hi=hi,
                             x0=x0,y0=y0,x1=x1,y1=y1,fx=v[7],fy=v[7],cx=v[8],cy=v[9],
                             **{f'd{n}':d for n,d in enumerate(D)},
                             ref_x=pos[i,k,0],ref_y=pos[i,k,1],ref_z=pos[i,k,2],
                             target=target,box_x=x,box_y=y,box_w=w,box_h=h,side=side)
                    measured=measure(im,bg,lo,hi,y0,y1)
                    row['returned']=int(measured is not None)
                    if measured:
                        geometry,shape=measured
                        row.update(geometry)
                        row.update(describe(shape,side))
                    manifest.append(row)
        clip.release()
        print(cam,len(manifest)//7,'accepted cumulative',sum(r['returned'] for r in manifest),'valid masks',flush=True)
    assert len(log)==128 and len(manifest)==7*sum(r['status']=='accepted' for r in log)
    table(BASE/'selection.csv',log)
    table(BASE/'manifest.csv',manifest)


if __name__=='__main__':run()

