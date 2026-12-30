"""Run the CTU checkpoint adapter on paired MAV6D crops of the eight common test flights.
No full-view observations, background or crop metadata are passed to the detector.
"""
import itertools,sys,csv,hashlib,time,argparse
from pathlib import Path

import numpy as np
import cv2
import torch
from network import detector,BASE
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
import trial as t

def transform(lo,hi,native):
    # Letterbox to 640 square, with fixed original image scale in the primary arm.
    width=(hi-lo) if native else 1920
    ratio=640/max(1080,width)
    w,h=round(width*ratio),round(1080*ratio)
    return (w,h),ratio,(640-w)/2,(640-h)/2

def views(native):
    # Use the existing controlled-intervention coordinates.
    tests=t.manifest(ROOT/'outputs/trial.csv')
    full={(r['air'],r['seq'],r['idx']):r for r in tests if r['fraction']=='1.0'}
    rows={(r['air'],r['seq'],r['idx']):r for r in t.manifest(ROOT/'extended.csv')}
    for key,entry in full.items():
        if entry['cross']!='0' or entry['clear']!='True' or entry['uniform']!='1':continue
        air,seq,idx=key
        path=t.DATA/air/'JPEGImages'/rows[key]['file']
        data=path.read_bytes()
        assert hashlib.sha256(data).hexdigest()==rows[key]['sha256']
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        assert img.shape==(1080,1920,3)
        w=int(entry['w'])
        x=round(float(entry['u'])-(w-1)/2)
        for f in (1.,.5,.75,.25):
            end=int(np.ceil(f*w))
            cuts=[(0,1920,'both')] if f==1. else [(0,x+end,'left'),(x+w-end,1920,'right')]
            for lo,hi,keep in cuts:
                if native:
                    frame=img[:,lo:hi]
                else:
                    # Fill every removed pixel at native resolution before resampling.
                    frame=np.full_like(img,114)
                    frame[:,lo:hi]=img[:,lo:hi]
                size,_,dx,dy=transform(lo,hi,native)
                bgr=cv2.resize(frame,size,interpolation=cv2.INTER_LINEAR)
                out=np.full((640,640,3),114,dtype=np.uint8)
                top,left=int(dy),int(dx)
                out[top:top+size[1],left:left+size[0]]=bgr[:,:,::-1]
                yield dict(air=air,seq=seq,idx=int(idx),fraction=f,keep=keep,lo=lo,hi=hi),out

def measure(model,items,archive,device,native):
    batch=torch.from_numpy(np.stack([img for _,img in items])).to(device).permute(0,3,1,2).contiguous().float()/255.
    for (info,_),(xy,conf) in zip(items,model(batch)):
        air=info['air']
        pts=np.array(list(itertools.product(*t.LIMITS[air])))
        info.update(confidence=conf,status='miss')
        if xy is not None:
            _,ratio,dx,dy=transform(info['lo'],info['hi'],native)
            xy[:,0]-=dx
            xy[:,1]-=dy
            xy/=ratio
            # Undo the crop by restoring original absolute pixel coordinates before PnP.
            if native:xy[:,0]+=info['lo']
            pix=xy[1:].astype(np.float64)
            info.update(status='failed')
            try:
                ok,rv,tv=cv2.solvePnP(pts,pix,t.K,t.D,flags=cv2.SOLVEPNP_ITERATIVE)
                if ok:
                    rv,tv=cv2.solvePnPRefineLM(pts,pix,t.K,t.D,rv,tv)
                    center=tv[:,0]+cv2.Rodrigues(rv)[0]@pts.mean(0)
                    if np.isfinite(center).all():
                        info.update(status='ok',x_m=center[0],y_m=center[1],z_m=center[2])
                        record=archive[air,info['seq']]
                        i=info['idx']
                        ref=t.optical(air,np.array(record['pos'][i]),record['quat'][i])
                        info['cm']=100*np.linalg.norm(center-ref)
            except cv2.error:pass
        yield info

@torch.inference_mode()
def main():
    args=argparse.ArgumentParser()
    group=args.add_mutually_exclusive_group()
    group.add_argument('--strongest',action='store_true',help='Post hoc sensitivity using the strongest candidate for all candidate counts.')
    group.add_argument('--unpadded',action='store_true',help='Crop to the retained pixels before letterboxing.')
    opts=args.parse_args()
    native=opts.unpadded
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32=False
    print('Device',device,torch.__version__,cv2.__version__,flush=True)
    archive=t.read_archive()
    prior={(r['air'],r['seq'],int(r['idx'])):float(r['xyz']) for r in t.manifest(ROOT/'outputs/pose_diagnostics.csv')}
    out=BASE/('unpadded.csv' if native else 'strongest.csv' if opts.strongest else 'observed.csv')
    out.parent.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    count=0
    models={}
    validation=[]
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames='air seq idx fraction keep lo hi confidence status x_m y_m z_m cm'.split())
        w.writeheader()
        for air,grp in itertools.groupby(views(native),key=lambda t:t[0]['air']):
            if air not in models:models[air]=detector(air,device,strongest=opts.strongest)
            while (items:=list(itertools.islice(grp,4))):
                for row in measure(models[air],items,archive,device,native):
                    w.writerow(row)
                    if row['fraction']==1 and row['status']=='ok':
                        source=prior[air,row['seq'],row['idx']]
                        validation.append(abs(source-row['cm']))
                        if len(validation)<=5:print('Uncut source / estimate',source,row['cm'],flush=True)
                    count+=1
                if count%112==0 or count==4:
                    print(air,count,round(time.monotonic()-start,2),'seconds. Median abs dif cm',np.median(validation),flush=True)
                    f.flush()
    assert count==244*7,count
    print('Original images compared',len(validation),np.percentile(validation,[0,50,95,100]))
if __name__=='__main__':main()

