"""Check fresh-trial outputs independently of the prediction code on a raw-input install."""
from pathlib import Path
import csv
import json
import tarfile
import numpy as np
import pandas as pd
import prepare as src
from check_sequences import A,D,K,LIMITS

BASE=src.BASE
def ray(x,y):
    u,v=(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1]
    a,b=u,v
    k1,k2,p1,p2,k3=D
    for _ in range(30):
        s=a*a+b*b
        k=1+s*(k1+s*(k2+s*k3))
        a,b=(u-2*p1*a*b-p2*(s+2*a*a))/k,(v-2*p2*a*b-p1*(s+2*b*b))/k
    return np.column_stack([a,b,np.ones_like(a)])

def verify():
    d=pd.read_csv(BASE/'fresh_trial.csv')
    with tarfile.open(src.ARCHIVE) as f:
        part=json.load(f.extractfile('data/mavic2_test/test.json'))
    lookup={v['orig_session']+'/'+v['orig_sequence']:v for v in part.values()}
    q=np.array([lookup[r.seq]['quat'][r.idx] for r in d.itertuples()])
    q/=np.linalg.norm(q,axis=1)[:,None]
    v=q[:,:3]
    off=np.array([-.08314,.005005,-.04])
    pts=np.asarray([lookup[r.seq]['pos'][r.idx] for r in d.itertuples()])+off+2*np.cross(v,q[:,3,None]*off+np.cross(v,off))
    target=pts@A[:,:3].T+A[:,3]
    np.testing.assert_allclose(target,d[['ref_x','ref_y','ref_z']].to_numpy(),atol=1e-12)
    target=target[d.returned]
    s=d[d.returned]
    low=1.3999009993541587
    u=s.u.to_numpy()+.5*s.side.to_numpy()*np.maximum(0,low*s.h.to_numpy()-s.w.to_numpy())
    r=ray(u,s.v.to_numpy())
    floors=100*np.linalg.norm(np.cross(target,r),axis=1)/np.linalg.norm(r,axis=1)
    depth=.1777664056926101*K[1,1]/s.h.to_numpy()
    norm=100*np.linalg.norm(target-r*depth[:,None],axis=1)
    print('Max absolute discrepancies cm: low, low_xyz',np.abs(s.low-floors).max(),np.abs(s.low_xyz-norm).max())
    np.testing.assert_allclose(s.low,floors,atol=.005,rtol=0)
    np.testing.assert_allclose(s.low_xyz,norm,atol=.005,rtol=0)
    k=['air','seq','idx']
    e=s[s.fraction<1].groupby(k+['fraction']).size()
    print('Complete pairs',sum(e==2),'partial pairs',sum(e==1))
    z=s[(s.fraction==.5)].groupby(['seq','idx'])[['mid','low','mid_xyz','low_xyz']].mean().groupby('seq').mean()
    print('Half-span check',z.mean().round(4).to_dict())
    print('Check by session',z.groupby(z.index.str[:2]).mean().round(4).to_dict())
if __name__=='__main__': verify()

