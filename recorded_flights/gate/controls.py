"""Post hoc range controls and orthogonal error components for MAV6D.

Run python -B gate/controls.py after gate/evaluate.py. Requires measured.csv.gz
and results/mav.csv only, no archive or saved model. All reported errors and
paired differences are in centimetres. Positive control-minus-crop contrasts
favour the crop-trained tree on the specified ray.
"""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from policy import B,O,F,ID,K,fit,complete,metrics,ray

# MAV6D sensor intrinsics and OpenCV distortion order from check_sequences.py.
CAM=np.array([[1979.4,0.,976.8189],[0.,1979.1,533.9717],[0.,0.,1.]])
DIST=np.array([-.2306,.1497,-.00089582,-.00086321,-.0522086113480487])
POLICIES=['never','only_u','only_z','always','gate']
COMPONENTS=['position','perp','along']

def panels(g):
    q=complete(g)
    orig=g[g.fraction==1]
    crossing=orig[orig.cross==1]
    yield 'balanced',q
    yield 'systematic',orig[orig.uniform==1]
    yield 'projected',crossing
    yield 'systematic_cross',crossing[crossing.uniform==1]
    yield 'targeted_cross',crossing[crossing.uniform==0]
    for f in [1,.75,.5,.25]:
        yield str(int(100*f)),q[q.fraction==f]

def measures(raw):
    fitting=complete(raw[raw.role=='fit'])
    base=fitting[fitting.fraction==1].copy()
    test=raw[(raw.role=='test')&(raw.returned==1)]
    assert len(base)==641 and base.groupby(F).ngroups==46
    assert not set(map(tuple,base[F].values))&set(map(tuple,test[F].values))
    assert len(test)==3429 and test.groupby(F).ngroups==41
    assert not raw.duplicated(K).any()
    g=metrics(test,fit(raw),CAM,DIST)
    ref=g[['ref_x','ref_y','ref_z']].to_numpy()
    # Pool one value per complete training original within each aircraft type.
    base['height_m']=base.h*base.ref_z/CAM[1,1]
    cal=base.groupby('air').ref_z.quantile([.05,.50,.95]).unstack()
    cal['height_m']=base.groupby('air').height_m.median()
    print(cal.to_string())
    lo,med,hi,eff=cal.loc[g.air].to_numpy().T
    depths=dict(median=med,height_clip=np.clip(CAM[1,1]*eff/g.h.to_numpy(),lo,hi),
                intact_clip=np.clip(g.z0.to_numpy(),lo,hi),intact=g.z0.to_numpy(),
                crop=g.z1.to_numpy(),crop_clip=np.clip(g.z1.to_numpy(),lo,hi))
    a,b,c=[ray(g,u,CAM,DIST) for u in (g.u,g.u1,g.ug)]
    for name,r in [('mid',a),('corrected',b)]:
        for k,z in depths.items():
            g[name+'_'+k]=100*np.linalg.norm(r*z[:,None]-ref,axis=1)
    for name,r,z in [('never',a,g.z0),('only_u',b,g.z0),('only_z',a,g.z1),
                     ('always',b,g.z1),('gate',c,g.zg)]:
        length=np.linalg.norm(r,axis=1)
        u=r/length[:,None]
        proj=(u*ref).sum(axis=1)
        assert np.all(proj>0) and np.all(z>0)
        g[name+'_perp']=100*np.linalg.norm(ref-u*proj[:,None],axis=1)
        g[name+'_along']=100*np.abs(length*z.to_numpy()-proj)
        g[name+'_position']=g[name]
        np.testing.assert_allclose(np.hypot(g[name+'_perp'],g[name+'_along']),g[name],
                                   rtol=1e-12,atol=1e-10)
    for col,name in [('mid_crop','only_z'),('corrected_crop','always'),
                     ('mid_intact','never'),('corrected_intact','only_u')]:
        np.testing.assert_allclose(g[col],g[name],rtol=0,atol=1e-10)
    return g,list(depths)

def paired(vals,draw):
    mean=vals.mean()
    lo,hi=np.percentile(vals.to_numpy()[draw].mean(axis=1),[2.5,97.5])
    return dict(diff=mean,lo=lo,hi=hi)

def run():
    raw=pd.read_csv(B/'measured.csv.gz')
    g,controls=measures(raw)
    old=pd.read_csv(O/'mav.csv',dtype={'panel':str})
    fields=[k+'_'+v for k in POLICIES for v in COMPONENTS]
    fields+=[k+'_'+v for k in ['mid','corrected'] for v in controls]
    bounds=[];components=[]
    for label,h in panels(g):
        by_width=h.groupby(ID+['fraction'])[fields].mean()
        by_image=by_width.groupby(ID).mean()
        by_flight=by_image.groupby(F).mean()
        # Direct weights independently check the hierarchy for every output.
        w=1/(h.groupby(ID+['fraction']).idx.transform('size')*
             h.groupby(ID).fraction.transform('nunique')*h.groupby(F).idx.transform('nunique'))
        check=h[fields].mul(w,axis=0).groupby([h.air,h.seq]).sum()
        np.testing.assert_allclose(check,by_flight,rtol=0,atol=1e-10)
        for group in ['all','mavic2','phantom4']:
            f=by_flight if group=='all' else by_flight[by_flight.index.get_level_values(0)==group]
            if not len(f):continue
            n=len(by_image) if group=='all' else (by_image.index.get_level_values(0)==group).sum()
            summary=old[(old.panel==label)&(old.group==group)&(old.base=='always')].iloc[0]
            assert len(f)==summary.flights and n==summary.images
            mean=f.mean()
            for name in POLICIES:
                np.testing.assert_allclose(mean[name+'_position'],summary[name],atol=1e-10,rtol=0)
            info=dict(panel=label,group=group,images=n,flights=len(f))
            draw=np.random.default_rng(301226).integers(len(f),size=(20000,len(f)))
            for k in ['mid','corrected']:
                y=k+'_crop'
                for v in controls:
                    if v=='crop':continue
                    x=k+'_'+v
                    bounds.append(dict(**info,ray=k,control=v,control_cm=mean[x],crop_cm=mean[y],
                                       **paired(f[x]-f[y],draw)))
            for comp in COMPONENTS:
                y=f[[k+'_'+comp for k in POLICIES]].copy()
                y.columns=POLICIES
                for a,b in [('always','only_z'),('gate','only_z'),('gate','always')]:
                    effect=paired(y[a]-y[b],draw)
                    if comp=='position' and a=='gate' and b=='always':
                        np.testing.assert_allclose(list(effect.values()),[summary['diff'],summary.lo,summary.hi],
                                                   atol=1e-10,rtol=0)
                    components.append(dict(**info,component=comp,**y.mean().to_dict(),
                                           contrast=a+'_minus_'+b,**effect))
    for data,file in [(bounds,'controls.csv'),(components,'decomposition.csv')]:
        table=pd.DataFrame(data)
        assert table.notna().all().all()
        table.to_csv(O/file,index=False)
        print(file,len(data))
if __name__=='__main__':
    with threadpool_limits(limits=2):run()

