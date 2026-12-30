"""Secondary check: predict the paired position gain of changing corner outputs.
Uses features, activations and training routines of the matched-crops study.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.ensemble import ExtraTreesRegressor
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B.parent/'matched'))
from train import read,update,optimize,ID,F,K,GROUPS,AIRS
from geometry import centers,adapt
O=B/'results'
O.mkdir(exist_ok=True)
INPUT=['confidence','scale','mavic','x0','y0','x1','y1','z0','z1','ratio_z','gap_ray','shift','delta_pixels',
       'w0','h0','w1','h1','ratio0','ratio1','border0','border1','spread0','spread1']
def measure(df,p,uv,air,panel):
    r=df.copy().reset_index(drop=True)
    r['panel']=panel
    r['mavic']=int(air=='mavic2')
    ref=r[['ref_x','ref_y','ref_z']].values
    a,b=[centers(air,q) for q in [p,uv]]
    r['returned']=(a[:,2]>0)&(b[:,2]>0)
    r['n0']=a[:,2]>0
    r['n1']=b[:,2]>0
    for j,(v,xy) in enumerate([(a,p),(b,uv)]):
        k=str(j)
        r['err'+k]=100*np.linalg.norm(v-ref,axis=1)
        r['x'+k],r['y'+k],r['z'+k]=v.T
        r['ray'+k]=100*np.linalg.norm(np.cross(v,ref),axis=1)/np.maximum(1e-8,np.linalg.norm(v,axis=1))
        arr=xy.reshape(-1,8,2).copy()
        arr[:,:,1]-=140
        w,h=np.ptp(arr,axis=1).T
        r['w'+k]=w;r['h'+k]=h;r['ratio'+k]=w/np.maximum(1e-6,h)
        r['border'+k]=np.minimum(arr,[640,360]-arr).min(axis=(1,2))
        r['spread'+k]=np.linalg.norm(arr.std(1),axis=1)
    r['ratio_z']=r.z1/np.maximum(1e-6,r.z0)
    r['gap_ray']=np.linalg.norm(np.cross(a,b),axis=1)/np.maximum(1e-8,np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
    r['shift']=np.linalg.norm(a-b,axis=1)
    r['delta_pixels']=np.linalg.norm(uv-p,axis=1)
    return r[K+['panel','returned','n0','n1','err0','err1','ray0','ray1']+INPUT]
def generate():
    rows=[]
    for a in AIRS:
        df,x,p,target=read(a,GROUPS)
        folds=df.seq.map({k:i%4 for i,k in enumerate(sorted(df.seq.unique()))})
        for fold in range(4):
            test=df[folds==fold]
            tr=df[folds!=fold]
            assert set(tr.seq).isdisjoint(test.seq)
            pars,_,_,_=optimize(tr,x,p,target)
            pred=update(test,x,p,pars)
            rows.append(measure(test,p[test.index],pred[test.index],a,'fit'))
        for k in ['first','session','natural']:
            df,x,p,target=read(a,[k])
            rows.append(measure(df,p,adapt(a,'all',df,x,p),a,k))
        print('cached',a,flush=True)
    d=pd.concat(rows,ignore_index=True)
    assert not d.duplicated(K).any()
    d.to_csv(B/'pose.csv.gz',index=False,compression={'method':'gzip','mtime':0})
def run():
    d=pd.read_csv(B/'pose.csv.gz')
    fit=d[(d.panel=='fit')&d.returned]
    test=d[(d.panel!='fit')&d.returned].copy()
    assert fit.groupby(F).ngroups==46 and test.groupby(F).ngroups==8
    assert set(map(tuple,fit[F].values)).isdisjoint(map(tuple,test[F].values))
    g=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=10,max_features=1.,random_state=301226,n_jobs=1)
    g.fit(fit[INPUT],fit.err0-fit.err1,sample_weight=1/fit.groupby(F).idx.transform('size'))
    test['gain']=g.predict(test[INPUT])
    test['select']=(test.gain>0).astype(int)
    test['policy']=np.where(test.select,test.err1,test.err0)
    test['oracle']=np.minimum(test.err0,test.err1)
    test['ray_policy']=np.where(test.select,test.ray1,test.ray0)
    records=[]
    for (panel,f),h in test.groupby(['panel','fraction']):
        old=d[(d.panel==panel)&(d.fraction==f)]
        m=h[h.groupby(ID).idx.transform('size')==(1 if f==1 else 2)]
        a=m.groupby(F)[['err0','err1','policy','oracle','select','ray0','ray1','ray_policy']].mean()
        rr=dict(panel=panel,width=f,views=len(old),original=sum(old.n0),adapted=sum(old.n1),
            both=len(h),paired=m.groupby(ID).ngroups,flights=len(a),**a.mean().to_dict())
        for name in ['err0','err1']:
            val=(a.policy-a[name]).values
            vals=np.random.default_rng(301226).choice(val,(20000,len(val))).mean(1)
            rr[name+'_diff']=val.mean()
            rr[name+'_lo'],rr[name+'_hi']=np.percentile(vals,[2.5,97.5])
        for mode,part in [('on',m[m.select==1]),('off',m[m.select==0])]:
            rr[mode+'_helps']=sum(part.err1<part.err0)
            rr[mode+'_harms']=sum(part.err1>part.err0)
        records.append(rr)
    t=pd.DataFrame(records)
    t.to_csv(O/'pose.csv',index=False)
    print(t[['panel','width','views','paired','err0','err1','policy','select']].round(3).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        if '--from-cells' in sys.argv:generate()
        run()

