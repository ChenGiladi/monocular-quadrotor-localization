"""Dataset 5 reference/timing diagnostics and Dataset 3 image-centre screening."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'internal'
PIN='2c857c97be71834d0791ae8ee4984ffb62b7680a'
FILES = [
 'dataset5/pose/fused_pose.txt','dataset5/camera-locations/campos.txt',
 *[f'dataset5/videos/cam{i}/cam{i}_frame_ts.txt' for i in range(6)],
 *[f'dataset3/detections/cam{i}.txt' for i in range(6)],
 *[f'dataset3/cam{i}.jpg' for i in range(6)]
]

def verify(online=False):
    checks = json.loads((ROOT/'input_sha256.json').read_text())
    for name in FILES:
        f = DATA/name
        if online and not f.is_file():
            import requests
            url=f'https://raw.githubusercontent.com/CenekAlbl/drone-tracking-datasets/{PIN}/{name}'
            r=requests.get(url, timeout=60)
            r.raise_for_status()
            assert hashlib.sha256(r.content).hexdigest()==checks[name]
            f.parent.mkdir(parents=True,exist_ok=True)
            f.write_bytes(r.content)
        assert hashlib.sha256(f.read_bytes()).hexdigest()==checks[name]

def norm(a):
    return np.linalg.norm(a,axis=-1)

def q(a):
    return {k:round(float(v),7) for k,v in zip(('min','p50','p95','max'),np.quantile(a,[0,.5,.95,1]))}

def check5():
    d=DATA/'dataset5'
    c=np.loadtxt(d/'camera-locations/campos.txt',skiprows=1,usecols=(1,2,3))
    a=np.loadtxt(d/'pose/fused_pose.txt',skiprows=1)
    t,r,s,status=a[:,0],a[:,1:4],a[:,7:10],a[:,10]
    assert a.shape==(1512,11) and np.isfinite(a).all() and c.shape==(6,3)
    assert (np.diff(t)>0).all() and (s>=0).all()
    assert set(status)=={0,1}
    out=dict(n=len(t),span_s=[t[0],t[-1]],step_s=q(np.diff(t)),reference={}, cameras=[])
    # Internal sensitivity only. Drop the current sample and interpolate directly
    # between its immediate temporal neighbours. Ties go to the earlier neighbour.
    left,mid,right=t[:-2],t[1:-1],t[2:]
    w=((mid-left)/(right-left))[:,None]
    lin=(1-w)*r[:-2]+w*r[2:]
    near=np.where(w<=.5,r[:-2],r[2:])
    lin_err=norm(lin-r[1:-1])
    nn_err=norm(near-r[1:-1])
    for k,take in [('all',np.ones(len(t),bool)),('status0',status==0),('status1',status==1)]:
        ok=take[:-2]&take[1:-1]&take[2:]
        dist=norm(r[take,None,:]-c[None,:,:])
        out['reference'][k]=dict(n=int(take.sum()),rss_axis_sd_mm=q(norm(s[take])*1000),slant_range_m=q(dist),
            leave_one_out_n=int(ok.sum()),loo_linear_cm=q(100*lin_err[ok]),loo_nearest_cm=q(100*nn_err[ok]),
            linear_better=int(np.sum(lin_err[ok]<nn_err[ok])))
    gaps=[]
    dis=[]
    for i,ci in enumerate(c):
        f,fs=np.loadtxt(d/f'videos/cam{i}/cam{i}_frame_ts.txt',skiprows=1).T
        assert np.array_equal(f,np.arange(1,len(f)+1))
        backwards=np.flatnonzero(np.diff(fs)<=0)
        assert all(fs[j]>t[-1] and fs[j+1]>t[-1] for j in backwards)
        u=fs[(fs>=t[0])&(fs<=t[-1])]
        b=np.searchsorted(t,u,side='right').clip(1,len(t)-1)
        a0=b-1
        h=t[b]-t[a0]
        z=((u-t[a0])/h)[:,None]
        assert z.min()>=0 and z.max()<=1
        est=r[a0]+z*(r[b]-r[a0])
        closest=np.where(z<=.5,r[a0],r[b])
        shift=norm(est-closest)
        fine=(status[a0]==0)&(status[b]==0)
        gaps.append(h)
        dis.append(shift)
        out['cameras'].append(dict(id=i,n_frames=len(f),non_increasing_frame_pairs_outside_overlap=len(backwards),overlap=len(u),fine_pairs=int(fine.sum()),
            overlap_gap_le_200ms=int((h<=.2).sum()),fine_pairs_gap_le_200ms=int((fine&(h<=.2)).sum()),
            slant_range_m=q(norm(est-ci)),linear_vs_nearest_cm=q(100*shift)))
    out['totals']={k:sum(i[k] for i in out['cameras']) for k in ['n_frames','overlap','fine_pairs','overlap_gap_le_200ms','fine_pairs_gap_le_200ms']}
    out['totals']['linear_vs_nearest_cm']=q(100*np.concatenate(dis))
    out['totals']['gap_s']=q(np.concatenate(gaps))
    return out

def check3():
    d=DATA/'dataset3'
    rows=[]
    for i in range(6):
        h,w=cv2.imread(str(d/f'cam{i}.jpg')).shape[:2]
        a=np.loadtxt(d/f'detections/cam{i}.txt',skiprows=1)
        assert np.isfinite(a).all()
        off=int((a[:,0]!=np.arange(1,len(a)+1)).sum())
        b=a[np.any(a[:,1:]!=0,axis=1)]
        edge=np.min(np.column_stack((b[:,1],b[:,2],w-b[:,1],h-b[:,2])),axis=1)
        assert (edge>=0).all()
        rows.append(dict(id=i, image_wh=[w,h], rows=len(a), frame_id_mismatch=off, nonzero=len(b),
            **{f'near_{scale}_per_mille_h':int((edge<h*scale/1000).sum()) for scale in (5,10,25,50)}))
    return dict(cameras=rows, totals={k:sum(i[k] for i in rows) for k in rows[0] if k not in ('id','image_wh')})

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--fetch',action='store_true')
    args=ap.parse_args()
    verify(args.fetch)
    res={'source_commit':PIN,'dataset5':check5(),'dataset3':check3()}
    (ROOT/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
    print(res['dataset5']['totals'],res['dataset5']['reference'],res['dataset3']['totals'])

