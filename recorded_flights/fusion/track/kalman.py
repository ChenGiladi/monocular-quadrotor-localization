"""Separate exploratory constant-velocity control, calibrated only on the earlier fitting flights."""
from pathlib import Path
import numpy as np,pandas as pd,cv2
from scipy.stats import chi2
from scipy.linalg import block_diag
from score import HERE,ROOT,PRIVATE,F,KEY,intervals,strata,metrics,reference,tr
import policy
OUT=HERE/'kalman_results'
REF=['ref_x','ref_y','ref_z']
I3=np.eye(3)
I6=np.eye(6)
NIS=float(chi2.ppf(.99,df=3))
def xyz(g):
    return policy.ray(g,g.u,tr.K,tr.D)*g.z.to_numpy()[:,None]
def moment(x):
    assert np.isfinite(x).all()
    return x.T@x/len(x)
def calibrate():
    raw=pd.read_csv(ROOT/'gate/measured.csv.gz')
    fit=policy.complete(policy.annotate(raw[raw.role=='fit']))
    clear=fit[fit.fraction==1].copy()
    assert clear.groupby(F).ngroups==46
    folds=pd.Series(index=clear.index,dtype=int)
    for air,g in clear.groupby('air'):
        folds.loc[g.index]=g.seq.map({s:i%4 for i,s in enumerate(sorted(g.seq.unique()))})
    for fold in range(4):
        a,b=clear[folds!=fold],clear[folds==fold]
        assert set(zip(a.air,a.seq)).isdisjoint(zip(b.air,b.seq))
        model=policy.tree(a,policy.FULL,a.ref_z)
        clear.loc[b.index,'z']=model.predict(b[policy.FULL])
    poses=tr.read_archive()
    R=[];V=[];A=[]
    for (air,s),g in clear.groupby(F):
        R.append(moment(xyz(g)-g[REF].to_numpy()))
        v=poses[air,s]
        pos=tr.optical(air,np.array(v['pos']),np.array(v['quat']))
        dt=np.diff(np.array(v['t']))
        assert (dt>0).all() and len(dt)>1
        vel=np.diff(pos,axis=0)/dt[:,None]
        acc=np.diff(vel,axis=0)/(.5*(dt[1:]+dt[:-1]))[:,None]
        V.append(moment(vel));A.append(moment(acc))
    cov=[np.mean(group,axis=0) for group in (R,V,A)]
    for c in cov:assert (np.linalg.eigvalsh(c)>0).all()
    params=pd.DataFrame([dict(parameter=k,i=i,j=j,value=c[i,j]) for k,c in zip(('R','V','A'),cov) for i in range(3) for j in range(3)])
    params.to_csv(OUT/'covariances.csv',index=False)
    print('fit 46 flights',len(clear),'intact observations','innovation limit',NIS,'rms',np.sqrt(np.diagonal(np.array(cov),axis1=1,axis2=2)),flush=True)
    return cov,set(zip(clear.air,clear.seq))
def filter_track(t,obs,cov,limit):
    R,V,A=cov
    x=P=None; last=None; prev=None
    rows=[]
    for now,z in zip(t,obs):
        ok=np.isfinite(z).all()
        if prev is not None:assert now>prev
        if last is not None and now-last>.32:x=P=last=None
        accept=False;nis=np.nan
        if x is None:
            if ok:
                x=np.r_[z,np.zeros(3)];P=block_diag(R,V)
                last=now;accept=True
        else:
            dt=now-prev
            T=I6.copy();T[:3,3:]=dt*I3
            G=np.vstack([.5*dt*dt*I3,dt*I3])
            x=T@x
            P=T@P@T.T+G@A@G.T
            if ok:
                innov=z-x[:3]
                S=P[:3,:3]+R
                nis=float(innov @ np.linalg.solve(S,innov))
                if nis<=limit:
                    K=np.linalg.solve(S,P[:3,:]).T
                    x=x+K@innov
                    J=I6.copy();J[:,:3]-=K
                    P=J@P@J.T+K@R@K.T
                    last=now;accept=True
            assert np.isfinite(P).all() and np.linalg.eigvalsh(P).min()>-1.e-10
        prev=now
        p=np.full(3,np.nan) if x is None or x[2]<=0 else x[:3].copy()
        rows.append([*p,float(accept),nis])
    return np.asarray(rows)
def infer(cov,train):
    v=pd.read_csv(PRIVATE/'views.csv')[['view','t','air','seq']]
    assert len(set(zip(v.air,v.seq)))==41 and train.isdisjoint(zip(v.air,v.seq))
    d=pd.read_csv(PRIVATE/'streams.csv')[['episode','arm','frame','view']].merge(v[['view','t']],on='view',how='left')
    batches=[]
    for backend in ['gate','blind']:
        q=pd.read_csv(PRIVATE/('estimates_'+backend+'.csv'))
        g=d.merge(q,on='view',how='left',validate='m:1')
        g[['x','y','z']]=xyz(g)
        for (ep,arm),sub in g.groupby(['episode','arm'],sort=False):
            assert np.array_equal(sub.frame,np.arange(9))
            t=sub.t.to_numpy()
            observations=sub[['x','y','z']].to_numpy()
            for method,limit in [('kf_open',np.inf),('kf99',NIS)]:
                out=filter_track(t,observations,cov,limit)
                # Re-run every prefix without supplying any later observation.
                for k in range(1,len(t)):
                    prefix=filter_track(t[:k],observations[:k],cov,limit)
                    np.testing.assert_array_equal(prefix,out[:k])
                idx=sub[['episode','arm','frame','view']].copy()
                idx['backend']=backend;idx['method']=method
                idx[['x','y','z','accepted','nis']]=out
                batches.append(idx)
    p=pd.concat(batches,ignore_index=True)
    uv=cv2.projectPoints(p[['x','y','z']].to_numpy().astype('d'),np.zeros(3),np.zeros(3),tr.K,tr.D)[0]
    p[['u','v']]=uv.reshape(-1,2)
    assert p.duplicated(['episode','arm','frame','backend','method']).sum()==0
    assert p[p.frame<4].groupby(['episode','frame','method','backend'])[['x','y','z']].nunique(dropna=False).max().max()==1
    print('verified causal prefixes',len(p),'predictions',flush=True)
    return p
def score(p):
    z=metrics(p,reference(PRIVATE))
    # Use the actual camera coordinates output by the Kalman filter, even for off-sensor predictions.
    z['xyz_cm']=100*np.linalg.norm(z[['x','y','z']].to_numpy()-z[REF].to_numpy(),axis=1)
    z['within50']=100*(z.xyz_cm<=50).astype(float)
    z['cap100']=z.xyz_cm.clip(upper=100).fillna(100)
    base=pd.read_csv(PRIVATE/'scored_results.csv.gz')
    ref=base[base.backend.isin(['gate','blind'])&base.method.isin(['single','flow','motion','hold'])]
    d=pd.concat([ref,z],ignore_index=True)
    summary=[];paired=[]
    for (key,arm),g in d.groupby(['backend','arm']):
        stages={name:dict(strata(sub)) for name,sub in g.groupby('method')}
        for ph in ['during','strict','recovery']:
            if ph not in stages['single']:continue
            cols=['xyz_cm','within50','available','cap100','accepted']
            m={name:a[ph].set_index(F+KEY)[cols].sort_index() for name,a in stages.items()}
            tags=dict(backend=key,arm=arm,phase=ph)
            for name,r in m.items():
                assert r.index.equals(m['single'].index)
                hit=(m['single'].within50==100)
                rejected=(r.accepted==0)&hit
                if name=='single':rejected[:]=False
                summary.append(dict(**tags,method=name,flights=r.groupby(level=F).ngroups,n=len(r),
                    returns=r.xyz_cm.notna().sum(),single_hits=hit.sum(),rejected_good=rejected.sum(),
                    lost_hits=(rejected&(r.within50==0)).sum(),
                    **r[['xyz_cm','within50','available','cap100']].groupby(level=F).mean().mean().to_dict()))
            for name,ctrl in [('kf99','kf_open'),('kf99','single'),('kf99','hold'),('flow','kf99'),('motion','kf99')]:
                if name not in m:continue
                for metric in ['xyz_cm','within50','available','cap100']:
                    both=pd.concat([m[name][metric],m[ctrl][metric]],axis=1).dropna()
                    if not len(both):continue
                    both.columns=['a','b']
                    by=both.groupby(level=F).mean()
                    delta=by.a-by.b
                    lo,hi=intervals(delta.to_frame('d'))['d']
                    paired.append(dict(**tags,method=name,base=ctrl,metric=metric,flights=len(by),n=len(both),
                        mean=by.a.mean(),base_mean=by.b.mean(),delta=delta.mean(),lo=lo,hi=hi))
    for label,rows in [('summary',summary),('paired',paired)]:
        pd.DataFrame(rows).to_csv(OUT/(label+'.csv'),index=False,float_format='%.9g')
    r=pd.DataFrame(summary)
    print(r[(r.backend=='gate')&r.phase.isin(['during','strict'])].round(3).to_string(index=False),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cov,train=calibrate()
    p=infer(cov,train)
    p.to_csv(PRIVATE/'kalman.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    score(p)
