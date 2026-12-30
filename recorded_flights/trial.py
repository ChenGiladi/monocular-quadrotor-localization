"""Real-image intervention. Re-detect after each crop; references only score test rays."""
from select_images import *
from check_sequences import A,K,D,LIMITS
from scipy.spatial.transform import Rotation
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from functools import lru_cache

OUT=HERE/'outputs'
OUT.mkdir(exist_ok=True)
cv2.setNumThreads(1)
def manifest(f):
    return list(csv.DictReader(f.open(encoding='utf-8-sig')))
def keys(rows):
    return {(r['air'],r['seq']) for r in rows}
def ray(x,y):
    u=cv2.undistortPoints(np.array([[[x,y]]],float),K,D).reshape(2)
    return np.r_[u,1.]
def foreground(im,bg):
    d=cv2.absdiff(cv2.GaussianBlur(im,(5,5),0),cv2.GaussianBlur(bg,(5,5),0))
    mask=(cv2.max(cv2.max(d[:,:,0],d[:,:,1]),d[:,:,2])>35).astype(np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    n,l,s,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if n<2:return None
    i=s[1:,4].argmax()+1
    x,y,w,h,area=map(int,s[i])
    if area<5:return None
    return (x,y,w,h)
def score(r,p,z=None):
    t=max(0,float(p@r/(r@r)))
    return np.linalg.norm((t if z is None else z)*r-p)*100
def detect(im,bg,offset=0):
    b=foreground(im,bg)
    if b is None:return {}
    x,y,w,h=b
    left,right=x<=5,im.shape[1]-x-w<=5
    vertical=y<=5 or im.shape[0]-y-h<=5
    return dict(u=x+offset+(w-1)/2,v=y+(h-1)/2,w=w,h=h,left=left,right=right,
                vertical=vertical,side=int(right)-int(left),clear=not (left or right or vertical))
def optical(air,pos,q):
    rot=Rotation.from_quat(q).as_matrix()
    c=np.mean(LIMITS[air],axis=1)
    return (pos+rot@c)@A[:,:3].T+A[:,3]
def read_archive():
    lookup={}
    with tarfile.open(CTU/'internal/data_and_runs.tar.gz') as a:
        for air in LIMITS:
            for split in ('test','train'):
                for v in json.load(a.extractfile(f'data/{air}_{split}/{split}.json')).values():
                    key=(air,v['orig_session']+'/'+v['orig_sequence'])
                    assert key not in lookup
                    lookup[key]=v
    return lookup
@lru_cache(None)
def background(air,ses):
    return cv2.imread(str(HERE/'rgb/internal'/f'bg_{air}_{ses}.png'))
def readrow(r):
    air,seq,i=r['air'],r['seq'],int(r['idx'])
    f=DATA/air/'JPEGImages'/r['file']
    b=f.read_bytes()
    assert sha(b)==(r.get('sha256') or r['JPEGImages_sha256'])
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    bg=background(air,seq[:2])
    assert im.shape==bg.shape==(1080,1920,3)
    v=lookup[air,seq]
    p=np.array(v['pos'][i])
    ref=optical(air,p,v['quat'][i])
    return im,bg,ref,p@A[:,:3].T+A[:,3]
def calibration(rows):
    vals=[]
    for r in rows:
        im,bg,p,_=readrow(r)
        b=detect(im,bg)
        if not int(r['cross']) and b.get('clear'):
            vals.append(dict(air=r['air'],seq=r['seq'],idx=r['idx'],aspect=b['w']/b['h'],height=p[2]*b['h']/K[1,1]))
    df=pd.DataFrame(vals)
    df.to_csv(OUT/'fit.csv',index=False)
    return df.groupby('air')[['aspect','height']].median().to_dict('index')
def predict(b,m):
    extension=b['side']*max(0,m['aspect']*b['h']-b['w'])/2
    mid=ray(b['u'],b['v'])
    edge=ray(b['u']+extension,b['v'])
    z=K[1,1]*m['height']/b['h']
    return mid,edge,z,extension
def trial(r):
    im,bg,p,o=readrow(r)
    air=r['air']
    full=detect(im,bg)
    def item(b,fraction=1.,keep='both'):
        ans=dict(air=air,seq=r['seq'],idx=int(r['idx']),cross=int(r['cross']),uniform=int(r['uniform']),
                 fraction=fraction,keep=keep,returned=bool(b))
        if not b:return ans
        mid,edge,z,dx=predict(b,params[air])
        ans.update(b,extension=dx,depth=z,ref_z=p[2])
        for label,direction in (('mid',mid),('edge',edge)):
            ans[label]=score(direction,p)
            ans[label+'_xyz']=score(direction,p,z)
            ans[label+'_origin']=score(direction,o)
        return ans
    rows=[item(full)]
    if int(r['uniform']) and not int(r['cross']) and full.get('clear'):
        x=round(full['u']-(full['w']-1)/2)
        for frac in [.75,.50,.25]:
            w=int(np.ceil(frac*full['w']))
            for keep in ['left','right']:
                lo,hi=(0,x+w) if keep=='left' else (x+full['w']-w,im.shape[1])
                crop=detect(im[:,lo:hi].copy(),bg[:,lo:hi].copy(),lo)
                rows.append(item(crop,frac,keep))
    return rows
def pnp(rows):
    out=[]
    for air,seq in sorted(keys(rows)):
        v=lookup[air,seq]
        p=np.array(v['pos'])
        q=np.array(v['quat'])
        pred=np.array(v['pnp_pos'])
        bq=np.array(v['pnp_q'])
        assert np.isfinite(pred).all() and np.isfinite(bq).all()
        uv=project(air,p,q)
        cross=((uv[:,1:]<0)|(uv[:,1:]>=[1920,1080])).any(axis=(1,2))
        horizontal=((uv[:,1:,0]<0)|(uv[:,1:,0]>=1920)).any(axis=1)
        target=optical(air,p,q)
        est=optical(air,pred,bq)
        units=est/np.linalg.norm(est,axis=1)[:,None]
        longitudinal=((est-target)*units).sum(axis=1)
        assert (target*units).sum(axis=1).min()>0
        lengths=np.linalg.norm(est-target,axis=1)
        floor=np.linalg.norm(est-target-longitudinal[:,None]*units,axis=1)
        np.testing.assert_allclose(lengths**2,floor**2+longitudinal**2,atol=1e-11)
        for i in range(len(p)):
            out.append(dict(air=air,seq=seq,idx=i,cross=int(cross[i]),lateral=int(horizontal[i]),
                start=int(cross[i] and (not i or not cross[i-1])),range_m=np.linalg.norm(target[i]),
                xyz=100*lengths[i],floor=100*floor[i],along=100*abs(longitudinal[i]),
                tracker=100*np.linalg.norm(pred[i]-p[i])))
    d=pd.DataFrame(out)
    d.to_csv(OUT/'pose_diagnostics.csv',index=False)
    assert len(d)==4955 and d.cross.sum()==236
    print(d.groupby('cross').agg({'start':'sum','xyz':['size','mean','median'],'floor':'mean','along':'mean','range_m':'mean'}),flush=True)
if __name__=='__main__':
    sample=manifest(HERE/'extended.csv')
    fit=manifest(HERE/'rgb/calibration_manifest.csv')
    donor=manifest(HERE/'rgb/train_manifest.csv')
    groups=list(map(keys,[sample,fit,donor]))
    assert sum(map(len,groups))==len(set.union(*groups))
    assert len(sample)==480 and len(fit)==32 and len(donor)==36
    lookup=read_archive()
    params=calibration(fit)
    (OUT/'calibration.json').write_text(json.dumps(params,indent=2))
    print(params,flush=True)
    pnp(sample)
    with ThreadPoolExecutor(max_workers=4) as ex:
        rows=[r for block in ex.map(trial,sample) for r in block]
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'trial.csv',index=False)
    print(d.groupby('fraction').agg({'returned':['size','sum'],'mid':'mean','edge':'mean','mid_xyz':'mean','edge_xyz':'mean'}))
