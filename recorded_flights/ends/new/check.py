"""Independent checks of camera-frame target, iterative rays and Euclidean errors."""
import tarfile,json
import numpy as np
import pandas as pd
import prepare as src
from check_sequences import A,D,K

def unit_depth_ray(x,y):
    u,v=(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1]
    a,b=u,v
    k1,k2,p1,p2,k3=D
    for _ in range(30):
        s=a*a+b*b
        k=1+s*(k1+s*(k2+s*k3))
        a,b=(u-2*p1*a*b-p2*(s+2*a*a))/k,(v-2*p2*a*b-p1*(s+2*b*b))/k
    return np.column_stack([a,b,np.ones_like(a)])

def check():
    d=pd.read_csv(src.BASE/'trial.csv')
    manifest=pd.read_csv(src.BASE/'manifest.csv')
    src.verify(manifest.to_dict(orient='records'))
    cols=['air','seq','idx','cross']
    full=d[d.fraction==1]
    pd.testing.assert_frame_equal(full[cols].reset_index(drop=True),manifest[cols])
    measurements=pd.read_csv(src.ROOT/'outputs/fit.csv')
    lookup={}
    with tarfile.open(src.ARCHIVE) as f:
        for air in ['mavic2','phantom4']:
            data=json.load(f.extractfile(f'data/{air}_train/train.json'))
            lookup.update({(air,v['orig_session']+'/'+v['orig_sequence']):v for v in data.values()})
    q=np.asarray([lookup[r.air,r.seq]['quat'][r.idx] for r in d.itertuples()])
    q=q/np.linalg.norm(q,axis=1,keepdims=True)
    v=q[:,:3]
    offsets={'mavic2':[-.08314,.005005,-.04],'phantom4':[-.01,.01,-.055]}
    off=np.array([offsets[r.air] for r in d.itertuples()])
    origin=np.asarray([lookup[r.air,r.seq]['pos'][r.idx] for r in d.itertuples()])
    points=origin+off+2*np.cross(v,q[:,3,None]*off+np.cross(v,off))
    target=points@A[:,:3].T+A[:,3]
    np.testing.assert_allclose(target,d[['ref_x','ref_y','ref_z']].to_numpy(),atol=1e-12,rtol=0)
    s=d[d.returned]
    target=target[d.returned]
    q25=s.air.map(measurements.groupby('air').aspect.quantile(.25)).to_numpy()
    height=s.air.map(measurements.groupby('air').height.median()).to_numpy()
    x=s.u.to_numpy()+.5*s.side.to_numpy()*np.maximum(0,q25*s.h.to_numpy()-s.w.to_numpy())
    rays=unit_depth_ray(x,s.v.to_numpy())
    floors=100*np.linalg.norm(np.cross(target,rays),axis=1)/np.linalg.norm(rays,axis=1)
    depth=height*K[1,1]/s.h.to_numpy()
    spatial=100*np.linalg.norm(target-rays*depth[:,None],axis=1)
    np.testing.assert_allclose(s.low,floors,atol=.005,rtol=0)
    np.testing.assert_allclose(s.low_xyz,spatial,atol=.005,rtol=0)
    print('Maximum absolute differences in cm',np.max(np.abs(s.low-floors)),np.max(np.abs(s.low_xyz-spatial)))
    pairs=d[d.fraction<1].groupby(['air','seq','idx','fraction']).returned.sum()
    print('Complete pairs',sum(pairs==2),'one return',sum(pairs==1),'both missing',sum(pairs==0))
    print('Per model and session',full.assign(session=full.seq.str[:2],eligible=(full.cross==0)&(full.clear==True)).groupby(['air','session']).agg({'eligible':'sum','cross':'sum','idx':'size'}))

if __name__=='__main__':
    check()
