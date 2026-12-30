"""Second implementation of the half-span check. Does not import diagnostic.py."""
import csv,sys,ezc3d,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path("internal/data/Real_Data")
dest=Path(sys.argv[2]) if len(sys.argv)>2 else Path("outputs")
def rows(name):
    path=src/name
    rec=ezc3d.c3d(str(path/(name+'.c3d')))
    xyz=rec['data']['points'][:3].mean(1).T/1000
    for a in np.genfromtxt(path/'cameras_calibration.csv',delimiter=';',skip_header=1):
        boxes={}
        with (path/'dl_data'/(str(int(a[0]))+'.csv')).open() as fh:
            for r in csv.reader(fh):
                cand=np.array([float(x) for x in r[1:] if x]).reshape(-1,7)
                if len(cand):boxes[int(r[0])]=cand[cand[:,6].argmax(),:4]
        ids=np.array(sorted(boxes))
        b=np.stack([boxes[i] for i in ids])
        pos=Rotation.from_rotvec(a[4:7]).apply(xyz[4*ids])+a[1:4]/1000
        yield a,b,pos
def uv(q,a):
    k1,k2,p1,p2=a[10:14]
    u,v=(q-a[8:10,None])/a[7]
    x,y=u,v
    for n in range(5):
        r=x*x+y*y
        f=1+k1*r+k2*r*r
        dx=2*p1*x*y+p2*(r+2*x*x)
        dy=2*p2*x*y+p1*(r+2*y*y)
        x,y=(u-dx)/f,(v-dy)/f
    return np.column_stack([x,y,np.ones_like(x)])
def score(q,a,z,p):
    pred=uv(q,a)*z[:,None]
    angle=np.sum(p*pred,axis=1)/np.linalg.norm(p,axis=1)/np.linalg.norm(pred,axis=1)
    return np.stack([100*np.linalg.norm(p-pred,axis=1),np.rad2deg(np.arccos(np.clip(angle,-1,1)))])
W,H=np.median(np.concatenate([b[:,2:4]*p[:,2,None]/a[7] for a,b,p in rows('R02_D1')]),axis=0)
ref=list(csv.DictReader((dest/'summary.csv').open()))
errs=[]
for a,b,p in rows('R03_D1'):
    x,y,w,h=b.T
    z=a[7]*H/h
    mid=x+w/2
    for method,offset in [('height_midpoint',w/4),('height_intact_edge',(w-W*h/H)/2)]:
        left=score(np.array([mid+offset,y+h/2]),a,z,p)
        right=score(np.array([mid-offset,y+h/2]),a,z,p)
        val=(left+right).mean(1)/2
        row=next(r for r in ref if r['method']==method and r['removed_side']=='both' and r['retained_fraction']=='0.5' and r['camera']==str(int(a[0])))
        target=np.array([float(row['mean_error_cm']),float(row['mean_bearing_error_deg'])])
        errs.append(np.abs(val-target))
errs=np.array(errs)
assert errs.max()<1e-8
print('Half-span control, 4 cameras, 2 methods. Max absolute discrepancy [cm, deg]',errs.max(0))
