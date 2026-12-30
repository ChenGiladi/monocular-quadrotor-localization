"""Counterfactual clipping on frozen images. Usage: python -B clip.py PATH_TO_PUBLIC_REPOSITORY"""
from pathlib import Path
import csv, json, math, sys
import numpy as np
base = Path(sys.argv[1]).resolve()
out = Path(__file__).resolve().parent
sys.path.insert(0,str(base))
from geometry.observer import predict, _component, _bright, shadow_mask
from diagnostics.visibility.diagnose import extent

def inside(p, R, K, image):
    if p[2] <= extent(R[:,2]):
        return False
    for axis, length in enumerate((image.shape[1],image.shape[0])):
        for d, pixel in ((-1,-.5),(1,length-.5)):
            n = np.eye(3)[axis] - np.eye(3)[2]*(pixel-K[axis,2])/K[axis,axis]
            if d*(p@n)+extent(R@n)>0:
                return False
    return True

def trial(image,K,p,retained,side,bounds):
    start,stop=0,image.shape[1]
    left,right=bounds
    if retained!=100:
        count=math.ceil((right-left+1)*retained/100)
        if side=='R':
            stop=left+count
        else:
            start=right+1-count
    frame=image[:,start:stop]
    K=K.copy()
    K[0,2]-=start
    pred=predict(frame,K)
    if pred is None: return None
    v,u=np.nonzero(_component(_bright(frame)))
    ray=np.linalg.solve(K,[np.median(u),np.median(v),1.])
    z=ray@p/(ray@ray)
    dist=np.linalg.norm(z*ray-p)
    assert np.isclose(dist,np.linalg.norm(np.cross(ray,p))/np.linalg.norm(ray),atol=1.e-12)
    return 100*np.array([dist]+[np.linalg.norm(pred[m]-p) for m in names[1:]])

names=['floor','support','face_width','box_censored','shadow_height']
levels=[100,75,50,25]
def experiment(split):
    rows=json.loads((base/'results'/(split+'_rows.json')).read_bytes())
    last=None
    entries=[]
    for row in rows:
        scene,i=row['key'].rsplit('.',1)
        if scene!=last:
            last=scene
            with np.load(base/'data'/split/(scene+'.npz')) as a:
                assert a['angle']==0 and a['scale']==1
                rgb,K,poses=a['rgb'],a['K'],a['pose']
        frame=rgb[int(i)]
        p=np.array(row['gt'])
        if not inside(p,poses[int(i),:3,:3],K,frame):continue
        cols=np.where(shadow_mask(frame).any(0))[0]
        bounds=int(cols[0]),int(cols[-1])
        side='R' if p[0]>=0 else 'L'
        values=[trial(frame,K,p,level,side,bounds) for level in levels]
        assert np.allclose(values[0][1:],[row['errors'][m]*100 for m in names[1:]],atol=1e-7,rtol=0)
        entries.append((scene,row['key'],side,bounds,values))
    if split=='test':assert len(entries)==1282
    with (out/(split+'_pairs.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','frame','cut_from','left','right','retained_pct','common']+[n+'_cm' for n in names])
        for s,key,side,(left,right),vals in entries:
            common=all(v is not None for v in vals)
            for level,v in zip(levels,vals):
                w.writerow([s,key,side,left,right,level,int(common)]+(['']*len(names) if v is None else list(v)))
    alive=np.array([[v is not None for v in item[-1]] for item in entries])
    complete=[item for item in entries if all(v is not None for v in item[-1])]
    scenes=sorted({r[0] for r in complete})
    fam=np.array([s.rsplit('_',1)[0] for s in scenes])
    X=np.array([np.mean([r[-1] for r in complete if r[0]==s],axis=0) for s in scenes])
    rng=np.random.default_rng(25904)
    groups=[np.flatnonzero(fam==f) for f in np.unique(fam)]
    selections=np.concatenate([rng.choice(g,(10000,len(g))) for g in groups],axis=1)
    draws=np.stack([X[idx].mean(axis=1) for idx in np.array_split(selections,50)]).reshape(-1,len(levels),len(names))
    def summary(x):
        return np.column_stack([x[0],np.percentile(x[1:],[2.5,97.5],axis=0).T]).tolist()
    A=np.concatenate([X.mean(axis=0,keepdims=True),draws])
    delta=A[:,:,2]-A[:,:,1]
    result=dict(levels=levels,source_frames=len(entries),source_scenes=len(set(r[0] for r in entries)),
        detected=alive.sum(0).tolist(),paired_frames=len(complete),paired_scenes=len(scenes),
        family_counts={f:int((fam==f).sum()) for f in np.unique(fam)},
        cm={n:summary(A[:,:,i]) for i,n in enumerate(names)},
        box_gap=summary(A[:,:,3]-A[:,:,1]),gap=summary(delta),change_in_gap=summary(delta-delta[:,0,None]),
        change_in_floor=summary(A[:,:,0]-A[:,0,None,0]))
    print(split,len(entries),len(complete),len(scenes),result['detected'],flush=True)
    print(np.round(X.mean(0),3),np.round(result['change_in_gap'],3),flush=True)
    (out/(split+'_clip.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    experiment('test')
    experiment('replica')
