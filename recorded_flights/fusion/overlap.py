"""Compare natural MAV6D crossings with existing one-sided cuts, conditional on geometry.

Run python -B fusion/overlap.py after the matched feature and error runs. For an
offline replay with the derived geometry, add --geometry. The main cut pool is
the additional 160 images. The pooled check includes the earlier 244. Use only
acquisition-group-excluded fits and the optical box midpoint reference.

The design stage receives no visual ratings, return indicators or errors. Use
the native [lo, hi) interval and the distorted projections of all eight box
corners. Match a left crossing to a left cut (keep right) in exactly the same
flight, and conversely for a right crossing. Vertical or mixed crossings have
no corresponding intervention. Within each stratum normalize the retained
horizontal fraction and Euclidean range by their candidate standard deviations.
A Delaunay simplex gives nonnegative weights reproducing both covariates, without
extrapolation. The single nearest cut with replacement is a separate diagnostic,
including unsupported points. Neither procedure uses a distance threshold.
Estimation requires all three returned methods on the natural frame and each
positively weighted donor. A failed donor is never replaced using its outcome.

The output columns n and flights count the actual common support for each row.
Geometry distribution quantiles are image-level. Error means and paired intervals
give each contributing flight equal weight, resampling whole flights 20,000 times
with seed 301226. For each score, difference is natural minus artificial in cm.
The two method contrasts are differences of differences. A simplex interpolates
errors between existing cuts, without creating counterfactual image measurements.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

HERE=Path(__file__).resolve().parent
M=HERE.parent/'matched'
PRIVATE=HERE/'internal'
CACHE=PRIVATE/'overlap_geometry.csv.gz'
F=['air','seq']
ID=F+['idx']
K=['group']+ID+['fraction','keep']
COV=['retained','range_m']
Y=['raw','trained','sil']
COLUMNS=K+['lo','hi','xmin','xmax','ymin','ymax','range_m']

def geometry():
    pieces=[]
    for group in ('natural','session','first'):
        for air in ('mavic2','phantom4'):
            name=M/'internal'/f'{air}_{group}'
            d=pd.read_csv(name.with_suffix('.csv'),usecols=K+['lo','hi','ref_x','ref_y','ref_z'])
            assert (d.group==group).all() and (d.air==air).all()
            with np.load(name.with_suffix('.npz'),allow_pickle=False) as f:
                q=f['target'].astype(float).reshape(len(d),8,2)
            d['xmin'],d['ymin']=q.min(axis=1).T
            d['xmax'],d['ymax']=q.max(axis=1).T
            d['range_m']=np.linalg.norm(d[['ref_x','ref_y','ref_z']].to_numpy(),axis=1)
            pieces.append(d[COLUMNS])
    return pd.concat(pieces,ignore_index=True)

def derive(g):
    d=g[COLUMNS].copy().sort_values(K).reset_index(drop=True)
    assert not d.duplicated(K).any()
    assert len(d)==236+404*7
    assert np.isfinite(d[COLUMNS[6:]].to_numpy()).all()
    assert (d.range_m>0).all() and (d.xmax>d.xmin).all()
    assert ((d.lo>=0)&(d.hi<=1920)&(d.hi>d.lo)).all()
    d['retained']=(np.minimum(d.hi,d.xmax)-np.maximum(d.lo,d.xmin)).clip(lower=0)/(d.xmax-d.xmin)
    assert d.retained.between(0.,1.).all()
    nat=d[d.group=='natural'].copy()
    assert len(nat)==236 and (nat.fraction==1).all() and (nat.lo==0).all() and (nat.hi==1920).all()
    l=nat.xmin<0;r=nat.xmax>=1920;vert=(nat.ymin<0)|(nat.ymax>=1080)
    assert (l|r|vert).all()
    nat['edge']=np.select([l&~r&~vert,r&~l&~vert,vert&~(l|r)],['L','R','vertical'],default='mixed')
    cuts=d[(d.group!='natural')&(d.fraction<1)].copy()
    assert len(cuts)==2424 and cuts.groupby(ID).ngroups==404
    assert (cuts.groupby(ID).size()==6).all()
    assert (cuts.xmin>=0).all() and (cuts.xmax<1920).all()
    assert (cuts.ymin>=0).all() and (cuts.ymax<1080).all()
    assert ((cuts.keep=='right')==((cuts.lo>0)&(cuts.hi==1920))).all()
    assert ((cuts.keep=='left')==((cuts.hi<1920)&(cuts.lo==0))).all()
    assert set(map(tuple,nat[ID].values)).isdisjoint(map(tuple,cuts[ID].values))
    cuts['edge']=cuts.keep.map({'left':'R','right':'L'})
    return nat,cuts

def design(nat,cuts):
    # The only inputs used are flight, direction, projected span and metric range.
    pairs=[]
    for keys,subset in nat[nat.edge.isin(['L','R'])].groupby(F+['edge']):
        air,seq,edge=keys
        pool=cuts[(cuts.air==air)&(cuts.seq==seq)&(cuts.edge==edge)]
        assert len(pool)>=3
        raw=pool[COV].to_numpy()
        target=subset[COV].to_numpy()
        sigma=raw.std(axis=0)
        assert np.all(sigma>0)
        origin=raw.mean(axis=0)
        x=(raw-origin)/sigma
        q=(target-origin)/sigma
        hull=Delaunay(x)
        for i,(at,simplex) in enumerate(zip(q,hull.find_simplex(q))):
            k=subset.index[i]
            diff=np.linalg.norm(x-at,axis=1)
            closest=int(diff.argmin())
            below=target[i]<raw.min(axis=0)
            above=target[i]>raw.max(axis=0)
            head=dict(natural_id=k,inside=int(simplex>=0),below_width=int(below[0]),above_width=int(above[0]),
                      below_range=int(below[1]),above_range=int(above[1]),nearest_distance=diff[closest])
            pairs.append(dict(**head,method='nearest',donor_id=pool.index[closest],weight=1.))
            if simplex<0:continue
            tr=hull.transform[simplex]
            b=tr[:2]@(at-tr[2])
            w=np.r_[b,1-b.sum()]
            assert w.min()>-1.e-10
            w=np.clip(w,0.,1.);w/=w.sum()
            vertices=hull.simplices[simplex]
            np.testing.assert_allclose(w@raw[vertices],target[i],rtol=0,atol=1.e-10)
            for vertex,weight in zip(vertices,w):
                if weight>0:
                    pairs.append(dict(**head,method='simplex',donor_id=pool.index[vertex],weight=weight))
    return pd.DataFrame(pairs)

def measured(nat,cuts):
    # Join only after all candidate identities and weights have been fixed.
    b=pd.read_csv(M/'results/boundary.csv.gz')
    b=b[b.group=='natural']
    z=pd.read_csv(M/'results/measurements.csv.gz',dtype={'fold':str})
    z=z[(z.fit=='omit')&(z.fraction<1)]
    assert (z.fold==z.seq.str[:2]).all()
    def attach(table,results,cols):
        assert len(table)==len(results)
        idx=table.set_index(K).index
        val=results.set_index(K)[cols]
        assert val.index.is_unique and idx.isin(val.index).all()
        d=table.copy()
        for k in cols:d[k]=val.loc[idx,k].to_numpy()
        return d
    a=attach(nat,b,['visual',*Y])
    c=attach(cuts,z,Y)
    a=a[a.visual=='yes']
    assert len(a)==148
    a=a.dropna(subset=Y)
    assert len(a)==147 and a.groupby(F).ngroups==7
    np.testing.assert_allclose(a.groupby(F)[Y].mean().mean(),[19.2289929048,36.5631760088,40.3007010541],atol=1.e-8)
    return a,c

def match(a,c,plan,method):
    use=plan[(plan.method==method)&plan.natural_id.isin(a.index)]
    result=[]
    for k,b in use.groupby('natural_id'):
        source=a.loc[k]
        donor=c.loc[b.donor_id]
        assert (donor.air==source.air).all() and (donor.seq==source.seq).all()
        assert (donor.edge==source.edge).all()
        if donor[Y].isna().any().any():continue
        w=b.weight.to_numpy()
        assert np.isclose(w.sum(),1.) and min(w)>0
        v=w@donor[COV+Y].to_numpy()
        if method=='simplex':np.testing.assert_allclose(v[:2],source[COV].to_numpy(float),atol=1.e-10,rtol=0)
        delta=np.abs(donor[COV].to_numpy()-source[COV].to_numpy(float))
        row=source.to_dict()
        row.update(natural_id=k,n_donors=len(w),inside=int(b.inside.iloc[0]),
                   abs_width_gap=w@delta[:,0],abs_range_gap=w@delta[:,1])
        row.update({'cut_'+col:val for col,val in zip(COV+Y,v)})
        result.append(row)
    return pd.DataFrame(result)

def info(n):
    return dict(n=len(n),flights=n.groupby(F).ngroups,n_left=int((n.edge=='L').sum()),
                n_right=int((n.edge=='R').sum()),n_vertical=int((n.edge=='vertical').sum()),
                n_mixed=int((n.edge=='mixed').sum()),
                retained_min=n.retained.min(),retained_p25=n.retained.quantile(.25),
                retained_median=n.retained.median(),retained_p75=n.retained.quantile(.75),
                retained_max=n.retained.max(),range_min_m=n.range_m.min(),
                range_p25_m=n.range_m.quantile(.25),range_median_m=n.range_m.median(),
                range_p75_m=n.range_m.quantile(.75),range_max_m=n.range_m.max())

def estimates(d,panel,extra=None):
    tags=dict(panel=panel,**info(d),**(extra or {}))
    out=[]
    matched='cut_raw' in d
    g=d.copy()
    for pre in (['','cut_'] if matched else ['']):
        g[pre+'trained_minus_raw']=g[pre+'trained']-g[pre+'raw']
        g[pre+'trained_minus_sil']=g[pre+'trained']-g[pre+'sil']
    names=Y+['trained_minus_raw','trained_minus_sil']
    by=g.groupby(F).mean(numeric_only=True)
    if matched:
        tags.update(retained_mean=by.retained.mean(),cut_retained_mean=by.cut_retained.mean(),
                    range_mean_m=by.range_m.mean(),cut_range_mean_m=by.cut_range_m.mean(),
                    donor_abs_width_gap=by.abs_width_gap.mean(),donor_abs_range_gap_m=by.abs_range_gap.mean(),
                    supported_in_comparison=int(d.inside.sum()))
    if len(by)>1:
        ix=np.random.default_rng(301226).integers(0,len(by),(20000,len(by)))
    for m in names:
        y=by[m].to_numpy()
        row=dict(**tags,score=m,natural_cm=y.mean())
        if matched:
            z=by['cut_'+m].to_numpy()
            row.update(artificial_cm=z.mean(),difference_cm=(y-z).mean())
            if len(by)>1:
                delta=y-z
                lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
                loo=(delta.sum()-delta)/(len(by)-1)
                row.update(lo_cm=lo,hi_cm=hi,loo_min_cm=loo.min(),loo_max_cm=loo.max())
        if len(by)>1 and m.startswith('trained_minus'):
            q=np.percentile(y[ix].mean(axis=1),[2.5,97.5])
            row.update(natural_lo_cm=q[0],natural_hi_cm=q[1])
            if matched:
                q=np.percentile(z[ix].mean(axis=1),[2.5,97.5])
                row.update(artificial_lo_cm=q[0],artificial_hi_cm=q[1])
        out.append(row)
    return out

def main(use_cache=False):
    PRIVATE.mkdir(exist_ok=True)
    (HERE/'results').mkdir(exist_ok=True)
    if use_cache:geom=pd.read_csv(CACHE,float_precision='round_trip')
    else:
        geom=geometry()
        geom.to_csv(CACHE,index=False,compression={'method':'gzip','mtime':0})
    n,c=derive(geom)
    pools={'session':c[c.group=='session'],'pooled':c}
    plans={pool:design(n,x) for pool,x in pools.items()}
    pd.concat([d.assign(pool=k) for k,d in plans.items()]).to_csv(PRIVATE/'overlap_plan.csv',index=False)
    a,b=measured(n,c)
    a.to_csv(PRIVATE/'overlap_natural.csv',index=False)
    horiz=a[a.edge.isin(['L','R'])]
    rows=estimates(a,'natural_all')+estimates(horiz,'natural_horizontal')+estimates(a[a.edge=='vertical'],'natural_vertical')
    store=[]
    for pool,p in plans.items():
        h=p[(p.method=='nearest')&p.natural_id.isin(horiz.index)]
        assert set(h.natural_id)==set(horiz.index)
        for m in ['simplex','nearest']:
            match_rows=match(a,b,p,m)
            geometry_n=len(h) if m=='nearest' else int(h.inside.sum())
            control=pools[pool]
            meta=dict(pool=pool,method=m,controls=len(control),control_images=control.groupby(ID).ngroups,
                      horizontal_total=len(h),width_below=int(h.below_width.sum()),width_above=int(h.above_width.sum()),
                      range_below=int(h.below_range.sum()),range_above=int(h.above_range.sum()),
                      inside_hull=int(h.inside.sum()),geometry_n=geometry_n,missing_outcome=geometry_n-len(match_rows))
            if not len(match_rows):
                rows.append(dict(panel=pool+'_'+m,**meta,n=0,flights=0))
                continue
            members=p[(p.method==m)&p.natural_id.isin(match_rows.natural_id)]
            meta['distinct_donor_cuts']=members.donor_id.nunique()
            meta['distinct_donor_images']=b.loc[members.donor_id.unique()].groupby(ID).ngroups
            rows+=estimates(match_rows,pool+'_'+m,meta)
            store.append(match_rows.assign(pool=pool,method=m))
    q=pd.DataFrame(rows)
    pd.concat(store,ignore_index=True).to_csv(PRIVATE/'overlap_matches.csv',index=False)
    q.to_csv(HERE/'results/overlap.csv',index=False,float_format='%.10g')
    print(q[q.score.eq('raw')][['panel','n','flights','n_left','n_right','n_vertical','retained_median','range_median_m','width_above','range_below','range_above','inside_hull','missing_outcome','distinct_donor_images','donor_abs_width_gap','donor_abs_range_gap_m']].round(4).to_string(index=False))
    print(q[['panel','score','natural_cm','artificial_cm','difference_cm','lo_cm','hi_cm']].round(3).to_string(index=False))
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--geometry',action='store_true',help='use the archived derived geometry')
    main(ap.parse_args().geometry)
