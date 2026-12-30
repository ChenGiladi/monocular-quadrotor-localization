"""Join held-out reference positions only after temporal inference. Report equal-flight paired comparisons."""
import argparse,sys
from pathlib import Path
from functools import lru_cache
import numpy as np,pandas as pd,cv2
from prepare import HERE,PRIVATE,ROOT,tr
F=['air','seq']; KEY=['episode','frame']
REF=['ref_x','ref_y','ref_z']
METRICS=['available','within25','within50','within100','within50px','cap100','xyz_cm','depth_cm','pixel','angle','ray_cm']
PAIRS=[('flow','hold'),('motion','hold'),('flow','motion'),('hold','last'),('motion','last'),
       ('flow','last'),('flow','single'),('motion','single'),('last','single'),('hold','single'),
       ('flow_smooth','flow'),('flow_smooth','hold'),('flow_smooth','single')]
@lru_cache(None)
def draws(n):
    return np.random.default_rng(301226).integers(n,size=(10000,n),dtype=np.int16)
@lru_cache(None)
def weights(n):
    ids=draws(n)
    counts=np.zeros((len(ids),n))
    np.add.at(counts,(np.arange(len(ids))[:,None],ids),1)
    return counts/n
def intervals(d):
    assert len(d)
    bounds=np.percentile(weights(len(d))@d.to_numpy(),[2.5,97.5],axis=0)
    return dict(zip(d.columns,bounds.T))
def reference(src):
    q=pd.read_csv(PRIVATE/'manifest.csv')
    w=pd.read_csv(src/'views.csv')
    cols=F+['idx','stamp','t']+KEY+REF+['ref_u','ref_v','x_min','x_max','y_min','y_max']
    a=w[['view','condition','stamp','t']+F+['idx']+KEY].merge(q[cols],on=F+['idx','stamp']+KEY,validate='m:1',suffixes=('','_ref'))
    assert len(a)==len(w)
    np.testing.assert_allclose(a.t,a.t_ref,atol=1.e-12)
    p=pd.read_csv(src/'panels.csv')
    aud=a.merge(p,on='view',how='left',validate='1:1')
    # Verify box coverage independently using rectangular bounds.
    intersect=(aud.x1>aud.x_min)&(aud.x0<=aud.x_max)&(aud.y1>aud.y_min)&(aud.y0<=aud.y_max)
    allbox=(aud.x0<=aud.x_min)&(aud.x1>aud.x_max)&(aud.y0<=aud.y_min)&(aud.y1>aud.y_max)
    assert np.array_equal(aud.covers_box.fillna(0).to_numpy().astype(bool),allbox.to_numpy())
    aud['partial']=(aud.loss>0)&(aud.loss<1)&intersect&~allbox
    aud['total']=(aud.loss==1)&allbox
    aud['strict']=((aud.condition=='narrow')&aud.partial)|((aud.condition=='wide')&aud.total)
    aud['ms']=1000*(aud.t-aud.episode.map(q[q.frame==3].set_index('episode').t))
    return aud
def metrics(p,aud):
    d=p.merge(aud,on=['view']+KEY,how='left',validate='m:1')
    assert d.air.notna().all()
    assert (d.loc[~d.frame.between(4,6),'condition']=='clean').all()
    assert (d.loc[d.frame.between(4,6),'condition']==d.loc[d.frame.between(4,6),'arm']).all()
    uv=d[['u','v']].to_numpy(float)
    ray=np.column_stack([cv2.undistortPoints(uv.reshape(-1,1,2),tr.K,tr.D).reshape(-1,2),np.ones(len(d))])
    pos=ray*d.z.to_numpy()[:,None]
    target=d[REF].to_numpy()
    valid=np.isfinite(pos).all(axis=1)
    assert np.array_equal(valid,d.z.notna())
    d['available']=100*valid.astype(float)
    d['xyz_cm']=100*np.linalg.norm(pos-target,axis=1)
    d['depth_cm']=100*abs(d.z-d.ref_z)
    d['pixel']=np.linalg.norm(uv-d[['ref_u','ref_v']].to_numpy(),axis=1)
    cross=np.linalg.norm(np.cross(ray,target),axis=1)
    d['angle']=np.degrees(np.arctan2(cross,(ray*target).sum(axis=1)))
    d['ray_cm']=100*cross/np.linalg.norm(ray,axis=1)
    d['cap100']=d.xyz_cm.clip(upper=100).fillna(100)
    for r in [25,50,100]:
        d['within'+str(r)]=100*(d.xyz_cm<=r).astype(float)
    d['within50px']=100*(d.pixel<=50).astype(float)
    assert (d.loc[valid,'ray_cm']<=d.loc[valid,'xyz_cm']+1.e-8).all()
    return d
def strata(s):
    a=s[s.frame.between(4,6)]
    yield 'during',a
    if a.arm.iloc[0]!='clean':
        z=a[a.strict]
        yield 'strict',z
        ok=set(z.groupby('episode').size().loc[lambda n:n==3].index)
        yield 'strict_all3',z[z.episode.isin(ok)]
    yield 'pre',s[s.frame<4]
    yield 'recovery',s[s.frame>6]
    for i in range(4,9):yield 'frame'+str(i+1),s[s.frame==i]
def summ(d):
    rows=[]; paired=[]; flights=[]; recovery=[]
    for (backend,arm),sub in d.groupby(['backend','arm']):
        for method,g in sub.groupby('method'):
            after=g[g.frame>6]
            first=after[after.frame==7].set_index(F+['episode']).within50
            last=after[after.frame==8].set_index(F+['episode']).within50
            stable=pd.DataFrame(dict(first=first,second=last,one_of_two=np.maximum(first,last),
                   both=np.minimum(first,last),accepted=after.groupby(F+['episode']).accepted.max()*100))
            recovery.append(dict(backend=backend,arm=arm,method=method,episodes=len(stable),
                **stable.groupby(level=F).mean().mean().to_dict()))
        k=F+KEY
        sliced={method:dict(strata(g)) for method,g in sub.groupby("method")}
        for phase in ['during','strict','strict_all3','pre','recovery','frame5','frame6','frame7','frame8','frame9']:
            if arm=='clean' and phase.startswith('strict'):continue
            tags=dict(backend=backend,arm=arm,phase=phase)
            maps={}
            for method,grps in sliced.items():
                z=grps[phase]
                if not len(z):continue
                by=z.groupby(F)[METRICS].mean()
                item=dict(**tags,method=method,flights=len(by),episodes=z.episode.nunique(),n=len(z),
                         returns=z.z.notna().sum(),returned_flights=by.xyz_cm.notna().sum(),
                         hits50=int((z.within50>0).sum()),median_ms=z.ms.median(),
                         **by.mean().to_dict())
                rows.append(item)
                if phase in ['during','strict','recovery']:
                    for (air,seq),flight in by.iterrows():
                        flights.append(dict(**tags,air=air,seq=seq,method=method,**flight.to_dict()))
                maps[method]=z.set_index(k)[METRICS].sort_index()
            if phase not in ['during','strict','strict_all3','recovery','frame7','frame8']:continue
            for method,base in PAIRS:
                if method not in maps or base not in maps:continue
                x=maps[method]; y=maps[base]
                assert x.index.equals(y.index) and x.index.is_unique
                for common,terms in [(False,['within25','within50','within100','within50px','cap100','available']),
                                      (True,['xyz_cm','depth_cm','pixel','angle','ray_cm'])]:
                    ix=(x.xyz_cm.notna()&y.xyz_cm.notna()) if common else x.available.notna()
                    if not ix.any():continue
                    u=x.loc[ix,terms].groupby(level=F).mean()
                    v=y.loc[ix,terms].groupby(level=F).mean()
                    dif=u-v
                    # Same resampled flight indices for both methods and all endpoints.
                    stats=dif.mean()
                    bounds=intervals(dif)
                    for term in terms:
                        lo,hi=bounds[term]
                        paired.append(dict(**tags,method=method,base=base,metric=term,
                          support='both_returned' if common else 'all_attempts',
                          flights=len(u),n=ix.sum(),mean=u[term].mean(),base_mean=v[term].mean(),
                          delta=stats[term],lo=lo,hi=hi,less=(dif[term]<-1.e-9).sum(),
                          equal=(dif[term].abs()<=1.e-9).sum(),greater=(dif[term]>1.e-9).sum()))
        print('scored',backend,arm,flush=True)
    return {name:pd.DataFrame(rows) for name,rows in [('summary',rows),('paired',paired),('flights',flights),('recovery',recovery)]}
def run(opts):
    src=PRIVATE if opts.rank==3 else PRIVATE/f'rank{opts.rank}'
    dest=HERE/opts.dest if opts.rank==3 else src/opts.dest
    assert opts.dest.isidentifier()
    dest.mkdir(exist_ok=True)
    p=pd.concat([pd.read_csv(src/(arg+'.csv.gz')) for arg in opts.inputs],ignore_index=True)
    assert not p.duplicated(['backend','arm','method']+KEY).any()
    aud=reference(src)
    coverage=[]
    for arm,g in aud[aud.condition!='clean'].groupby('condition'):
        coverage.append(dict(arm=arm,flights=g.groupby(F).ngroups,episodes=g.episode.nunique(),frames=len(g),
              median_loss=g.loss.median(),mean_loss=g.loss.mean(),no_overlap=(g.loss==0).sum(),
              loss100=(g.loss==1).sum(),corners=g.covers_box.sum(),strict=g.strict.sum(),
              strict_flights=g[g.strict].groupby(F).ngroups,strict_all3=g.groupby('episode').strict.all().sum(),
              median_ms=g.ms.median(),max_ms=g.ms.max()))
    d=metrics(p,aud)
    d.to_csv(src/('scored_'+opts.dest+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
    print(pd.DataFrame(coverage).to_string(index=False),flush=True)
    data=summ(d)
    data['coverage']=pd.DataFrame(coverage)
    for name,t in data.items():t.to_csv(dest/(name+'.csv'),index=False,float_format='%.9g')
    a=data['summary']
    print(a[(a.backend=='gate')&a.phase.isin(['strict','during','recovery'])][
          ['arm','phase','method','n','returns','within50','xyz_cm','pixel','ray_cm','cap100']].round(2).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rank',type=int,default=3)
    ap.add_argument('--dest',default='results')
    ap.add_argument('--inputs',nargs='+',default=['predictions'])
    run(ap.parse_args())
