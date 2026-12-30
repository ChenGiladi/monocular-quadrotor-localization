"""DPJAIT. Conditional geometry of supplied boxes relative to a Vicon marker centroid.
Run with Python 3.12, ezc3d, numpy and opencv-python. See README.md.
"""
from pathlib import Path
import csv, sys, json, hashlib
import ezc3d,cv2,numpy as np
SRC=Path(sys.argv[1]) if len(sys.argv)>1 else Path("internal/data/Real_Data")
OUT=Path(sys.argv[2]) if len(sys.argv)>2 else Path("outputs")
OUT.mkdir(exist_ok=True,parents=True)
PILOT='--pilot' in sys.argv
FILES={}
def inp(p):
    FILES[p.relative_to(SRC).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    return p
def extract(s):
    folder=SRC/s
    rec=ezc3d.c3d(str(inp(folder/f'{s}.c3d')))
    hd=rec['header']['points']
    assert hd['frame_rate']==100 and hd['first_frame']==0 and rec['parameters']['POINT']['UNITS']['value']==['mm']
    raw=rec['data']['points'][:3].transpose(2,1,0)*.001
    valid=((rec['data']['meta_points']['residuals'][0].T>=0).all(axis=1)&np.isfinite(raw).all(axis=(1,2)))
    print(s,raw.shape,valid.sum(),rec['parameters']['POINT']['LABELS']['value'])
    assert raw.shape[1:]==(4,3)
    world=raw[::4].mean(1)
    assert len(world)=={'R02_D1':1514,'R03_D1':1511}[s]
    m=np.loadtxt(inp(folder/'cameras_calibration.csv'),delimiter=';',skiprows=1)
    stats={'samples':len(raw),'valid':int(valid.sum()),'frames':len(world),'labels':list(rec['parameters']['POINT']['LABELS']['value']),'views':{}}
    cameras=[]
    for v in m:
        cam=str(int(v[0]))
        if PILOT and cam!='55260362':continue
        rot=cv2.Rodrigues(v[4:7])[0]
        pos=world@rot.T+.001*v[1:4]
        K=np.array([[v[7],0,v[8]],[0,v[7],v[9]],[0,0,1.]])
        rows=list(csv.reader(inp(folder/'dl_data'/f'{cam}.csv').read_text().splitlines()))
        frame_ids=[int(row[0]) for row in rows]
        assert frame_ids==sorted(set(frame_ids)) and frame_ids[0]>=0 and frame_ids[-1]<len(world)
        missing=len(world)-len(rows)
        multiple=invalid=border=0
        boxes=[]
        for i,row in zip(frame_ids,rows):
            assert i==int(row[0])
            ds=np.array([float(x) for x in row[1:] if x.strip()]).reshape(-1,7)
            if not len(ds):missing+=1;continue
            if len(ds)>1:multiple+=1
            x,y,w,h,_,_,conf=max(ds,key=lambda d:d[-1])
            if not valid[4*i]:invalid+=1;continue
            if x<=0 or y<=0 or x+w>=1924 or y+h>=1082:border+=1;continue
            assert w>0 and h>0 and pos[i,2]>0
            boxes.append([i,x,y,w,h])
        B=np.array(boxes)
        ids=B[:,0].astype(int)
        p=pos[ids]
        xy=cv2.projectPoints(p,np.zeros(3),np.zeros(3),K,v[10:])[0][:,0]
        dx=xy-B[:,1:3]-B[:,3:5]/2
        stat={'missing':missing,'multiple':multiple,'invalid':invalid,'border':border,'kept':len(ids),
              'median_centroid_gap_px':float(np.median(np.linalg.norm(dx,axis=1))),
              'median_xy_gap_px':np.median(dx,axis=0).tolist(),
              'min_depth_m':float(p[:,2].min()),'max_depth_m':float(p[:,2].max())}
        stats['views'][cam]=stat
        print(cam,stat)
        cameras.append((cam,K,v[10:],B,p))
    return cameras,stats

def scale(cams):
    # Median effective spans across calibration observations. Pixel-scale approximation.
    wh=np.vstack([b[:,3:5]*p[:,2,None]/K[0,0] for cam,K,D,b,p in cams])
    return np.median(wh,axis=0)
def predict(K,D,obs,W,H,side):
    # The crop fraction, discarded edge, ground truth and original width are not supplied.
    left,top,w,h=obs.T
    f=K[0,0]
    x=left+.5*w
    y=top+.5*h
    z=f*H/h
    def ray(u):
        xy=cv2.undistortPoints(np.column_stack([u,y]),K,D).reshape(-1,2)
        return np.column_stack([xy,np.ones_like(y)])
    out={'width':ray(x)*(f*W/w)[:,None], 'height_midpoint':ray(x)*z[:,None]}
    if side=='right':u=left+.5*h*W/H
    elif side=='left':u=left+w-.5*h*W/H
    else:u=x
    out['height_intact_edge']=ray(u)*z[:,None]
    return out
def measures(err,angle):
    return [len(err), *[float(x) for x in [np.mean(err), np.median(err), np.quantile(err,.95),np.mean(angle)]]]
def run():
    cal,summary=extract('R02_D1')
    if PILOT:
        subset=lambda pred:[(c,K,D,B[pred(B[:,0])],p[pred(B[:,0])]) for c,K,D,B,p in cal]
        test=subset(lambda i:i>=505)
        cal=subset(lambda i:i<505)
        other=None
    else:test,other=extract('R03_D1')
    W,H=scale(cal)
    output={'calibration':summary,'test':other,'calibration_n':sum(len(c[3]) for c in cal),
            'effective_width_m':float(W),'effective_height_m':float(H),
            'versions':{'opencv':cv2.__version__,'numpy':np.__version__,'ezc3d':ezc3d.__version__},'sha256':FILES}
    print('Scale',W,H)
    table=[]
    for frac in [1.,.75,.50,.25]:
        pool={}
        for cam,K,D,B,P in test:
            sides=['none'] if frac==1 else ['left','right']
            both={}
            for side in sides:
                obs=B[:,1:].copy()
                if side=='left':obs[:,0]+=(1-frac)*obs[:,2]
                obs[:,2]*=frac
                for method,pred in predict(K,D,obs,W,H,side).items():
                    err=np.linalg.norm(P-pred,axis=1)*100
                    ang=np.degrees(np.arctan2(np.linalg.norm(np.cross(P,pred),axis=1),(P*pred).sum(1)))
                    both.setdefault(method,[]).append(np.stack((err,ang),axis=1))
                    table.append([frac,cam,side,method,*measures(err,ang)])
            for method,arr in both.items():
                paired=np.mean(arr,axis=0)
                pool.setdefault(method,[]).append(paired)
                if frac!=1:table.append([frac,cam,'both',method,*measures(*paired.T)])
        for method,data in pool.items():
            both=np.vstack(data)
            table.append([frac,'pooled','none' if frac==1 else 'both',method,*measures(*both.T)])
            print(table[-1])
    with (OUT/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['retained_fraction','camera','removed_side','method','n_observations','mean_error_cm','median_error_cm','p95_error_cm','mean_bearing_error_deg']); w.writerows(table)
    (OUT/'audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()

