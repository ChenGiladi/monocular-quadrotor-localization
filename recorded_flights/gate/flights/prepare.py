"""Measure independent DPJAIT recordings before any method comparison."""
from pathlib import Path
import hashlib,sys,os,json,csv,math,importlib.util
import io
import numpy as np
import cv2,ezc3d
from fetch import IDS,OUT,BASE
ROOT=BASE.parents[1]
spec=importlib.util.spec_from_file_location('external_protocol',ROOT/'matched/external/prepare.py')
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
W,H=r.W,r.H
cv2.setNumThreads(1)
FRAMES={'R04_D2':14128}
def get_track(src,seq,n):
    c3d=ezc3d.c3d(str(src/(seq+'.c3d')))
    hd=c3d['header']['points']
    assert hd['frame_rate']==100 and hd['first_frame']==0
    assert c3d['parameters']['POINT']['UNITS']['value']==['mm']
    labels=c3d['parameters']['POINT']['LABELS']['value']
    group=np.asarray([x.split(':')[0] for x in labels])
    if seq.endswith('D1'):
        assert len(labels) in (4,5),labels
        group=np.array(['single']*len(labels))
    names=list(dict.fromkeys(group))
    print(seq,n,labels,flush=True)
    assert len(names)==int(seq[-1]),names
    points=c3d['data']['points'][:3].transpose(2,1,0)[::4]*.001
    residuals=c3d['data']['meta_points']['residuals'][0].T[::4]
    # R04 contains 14,128 video frames but only 56,508 motion-capture samples.
    # All tested midpoints precede the last available marker block.
    assert seq=='R04_D2' and len(points)==len(residuals)==14127
    assert max(times(n)[0])<len(points)
    valid=(residuals>=0).all(axis=1)&np.isfinite(points).all(axis=(1,2))
    world=np.stack([points[:,group==k].mean(axis=1) for k in names],axis=1)
    return names,world,valid
def isolated(dets):
    if not dets:return None,'no_detection'
    x,y,w,h=dets[0][:4].astype(int).tolist()
    if min(x,y,w,h)<=0 or x+w>=W or y+h>=H:return None,'border'
    a,b=max(0,x-24),max(0,y-24)
    c,e=min(W,x+w+24),min(H,y+h+24)
    if any(u<c and u+dw>a and v<e and v+dh>b for u,v,dw,dh,*_ in dets[1:]):return None,'second_box'
    return (0,0,x,y,w,h,a,b,c,e),''
def times(n):
    idx=((2*np.arange(32)+1)*n//64).tolist()
    ref=np.linspace(0,n-1,15).astype(int).tolist()
    ref=[i if i not in idx else i+1 for i in ref]
    assert len(set(ref))==15 and not set(idx)&set(ref)
    return idx,ref
def decode(path,n):
    idx,ref=times(n)
    raw=io.BytesIO()
    with path.open('rb') as fp:
        while data:=fp.read(16*1024*1024):raw.write(data)
    raw.seek(0)
    clip=cv2.VideoCapture(raw,cv2.CAP_FFMPEG,[])
    assert tuple(clip.get(k) for k in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FPS,cv2.CAP_PROP_FRAME_COUNT))==(W,H,25,n)
    frames=[]
    for i in ref:
        assert clip.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,frame=clip.read()
        assert ok and round(clip.get(cv2.CAP_PROP_POS_FRAMES))==i+1
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY))
    bg=np.median(np.stack(frames),axis=0).astype(np.uint8)
    del frames
    images={}
    for i in idx:
        assert clip.set(cv2.CAP_PROP_POS_FRAMES,i)
        ok,im=clip.read()
        assert ok and im.shape==(H,W,3) and round(clip.get(cv2.CAP_PROP_POS_FRAMES))==i+1
        images[i]=im
    clip.release()
    raw.close()
    return bg,images
def camera(seq,n,names,world,valid,src,v):
    cam=str(int(v[0]))
    r.SRC=src
    dets=r.boxes(cam)
    assert min(dets)>=0 and max(dets)<n
    A=np.array([[v[7],0,v[8]],[0,v[7],v[9]],[0,0,1.]])
    D=np.r_[v[10:],0.]
    assert len(D)==5
    pos=world@cv2.Rodrigues(v[4:7])[0].T+.001*v[1:4]
    idx,ref=times(n)
    path=src/(cam+'.avi')
    bg,images=decode(path,n)
    logs=[];out=[]
    for i in idx:
        candidates=dets.get(i,[])
        audit=dict(recording=seq,seq=cam,idx=i,detections=len(candidates),status='invalid_reference')
        logs.append(audit)
        if not valid[i] or not np.all(pos[i,:,2]>0):continue
        xy=cv2.projectPoints(pos[i],np.zeros(3),np.zeros(3),A,D)[0][:,0]
        if len(names)==1:
            match,audit['reasons']=isolated(candidates)
        else:
            match,audit['reasons']=r.choose(candidates,xy)
        if match is None:
            audit['status']='no_isolated_box'
            continue
        k,j,x,y,w,h,x0,y0,x1,y1=match
        audit.update(status='accepted',target=names[k],rank=j+1,conf=candidates[j][-1],
                    gap_px=np.linalg.norm(xy[k]-[x+.5*w,y+.5*h]),
                    inside=int(k in r.inside(xy,x,y,x+w,y+h)))
        im=images[i]
        audit['pixel_sha256']=hashlib.sha256(im).hexdigest()
        for f in r.FRACTIONS:
            for keep in (['both'] if f==1. else ['left','right']):
                side={'both':0,'right':-1,'left':1}[keep]
                lo=x+w-math.ceil(f*w) if keep=='right' else x0
                hi=x+math.ceil(f*w) if keep=='left' else x1
                row=dict(recording=seq,air='mavic2',seq=cam,idx=i,fraction=f,keep=keep,lo=lo,hi=hi,
                    x0=x0,y0=y0,x1=x1,y1=y1,fx=v[7],fy=v[7],cx=v[8],cy=v[9],
                    **{f'd{j}':d for j,d in enumerate(D)},
                    ref_x=pos[i,k,0],ref_y=pos[i,k,1],ref_z=pos[i,k,2],
                    target=names[k],box_x=x,box_y=y,box_w=w,box_h=h,side=side)
                measured=r.measure(im,bg,lo,hi,y0,y1)
                row['returned']=int(measured is not None)
                if measured:
                    geometry,shape=measured
                    row.update(geometry)
                    u,w0=row['u'],row['w']
                    lg=u-.5*(w0-1)-lo
                    rg=hi-1-u-.5*(w0-1)
                    lc,rc=lg<=5+1e-9,rg<=5+1e-9
                    row.update(contact=int(rc)-int(lc),left_gap=lg,right_gap=rg,
                               contact_left=int(lc),contact_right=int(rc),
                               cut_contact=int((lc and side<0) or (rc and side>0)))
                    row.update(r.describe(shape,row['contact']))
                out.append(row)
    assert len(logs)==32
    assert len(out)==7*sum(a['status']=='accepted' for a in logs)
    return out,logs,ref
def prepare(seq):
    n=FRAMES[seq]
    src=OUT/'Real_Data'/seq
    names,world,valid=get_track(src,seq,n)
    manifest=[];log=[];bg=[]
    for v in np.loadtxt(src/'cameras_calibration.csv',delimiter=';',skiprows=1):
        cases,events,indices=camera(seq,n,names,world,valid,src,v)
        manifest.extend(cases)
        log.extend(events)
        bg.append(dict(recording=seq,seq=str(int(v[0])),indices=' '.join(map(str,indices))))
        print(seq,str(int(v[0])),len(cases)//7,'eligible',flush=True)
    assert len(log)==128 and len(manifest)
    dest=BASE/'internal/derived'/seq
    dest.mkdir(exist_ok=True,parents=True)
    for label,rows in [('manifest',manifest),('selection',log),('backgrounds',bg)]:r.table(dest/(label+'.csv'),rows)
def combine(seqs):
    for label in ['manifest','selection','backgrounds']:
        rows=[]
        for seq in seqs:
            with (BASE/'internal/derived'/seq/(label+'.csv')).open() as fp:
                rows+=list(csv.DictReader(fp))
        r.table(BASE/(label+'.csv'),rows)
if __name__=='__main__':
    seqs=sys.argv[1:] or IDS
    for seq in seqs:prepare(seq)
    combine(seqs)

