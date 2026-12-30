"""Check a depth switch on fixed viewing rays. All inputs are axial metres.
Run at package root with python -B height_score.py. Use --from-images after
recomputing MAV6D trials to replace the derived offline observations.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

D=Path(__file__).resolve().parent
O=D/'height'/'scores'
ID=['air','seq','idx']
SEQ=ID[:2]
COLUMNS=['raw','constant','clip','switch']

def switch(z,lower,median,upper):
    """Depth rule uses only current inferred depth and calibration percentiles."""
    z,lower,median,upper=map(np.asarray,(z,lower,median,upper))
    if not all(np.isfinite(x).all() for x in (z,lower,median,upper)) or np.any(z<=0):
        raise ValueError('Expected finite positive depth')
    if not np.all((0<lower)&(lower<=median)&(median<=upper)):raise ValueError('Invalid depth limits')
    return np.where(z>upper,median,np.maximum(lower,z))

def collect():
    from trial import read_archive, optical, ray
    archive=read_archive()
    def center(air,seq,idx):
        v=archive[air,seq]
        return optical(air,np.array(v['pos'][idx]),v['quat'][idx])
    train=pd.read_csv(D/'outputs/fit.csv')
    train['z']=[center(r.air,r.seq,r.idx)[2] for r in train.itertuples()]
    assert train.groupby('air').size().to_dict()=={'mavic2':8,'phantom4':20}
    train[ID+['z']].to_csv(O/'training.csv',index=False)
    observations=[]
    paths={'initial':D/'outputs/trial.csv','follow':D/'outputs/follow_trial.csv'}
    paths['new']=D/'height/mavfresh/fresh_trial.csv'
    for name,path in paths.items():
        data=pd.read_csv(path)
        assert not data.duplicated(ID+['fraction','keep']).any()
        source=data[data.fraction==1].set_index(ID)
        ids=set(map(tuple,data[data.fraction<1][ID].values))
        for r in data.itertuples():
            j=(r.air,r.seq,r.idx)
            natural=(r.fraction==1 and name=='initial' and int(r.cross)==1)
            if j not in ids and not natural:continue
            full=source.loc[j]
            info=dict(sample='natural' if natural else name,air=r.air,seq=r.seq,idx=r.idx,
                      fraction=r.fraction,keep=r.keep,returned=int(r.returned))
            if r.returned:
                p=center(*j)
                assert np.isclose(r.ref_z,p[2])
                v=ray(r.u+(r.extension if name=='initial' else r.delta),r.v)
                assert np.isclose(np.linalg.norm(v*r.depth-p)*100,
                    r.edge_xyz if name=='initial' else r.low_xyz,atol=.0005)
                # Scalars suffice to reconstruct the Euclidean distance on a fixed ray.
                info.update(ray_norm=float(np.linalg.norm(v)), z_best=float(p@v/(v@v)),
                    floor=float(np.linalg.norm(np.cross(p,v))/np.linalg.norm(v)),depth=r.depth,
                    h=int(r.h),h0=None if natural else int(full.h),
                    disjoint=None if natural else int(abs(r.u-full.u)>(r.w+full.w)/2 or abs(r.v-full.v)>(r.h+full.h)/2))
            observations.append(info)
    pd.DataFrame(observations).to_csv(O/'observations.csv',index=False)

def evaluate():
    train=pd.read_csv(O/'training.csv')
    roi=train.groupby('air').z.quantile([.05,.5,.95]).unstack()
    roi.to_csv(O/'calibration.csv')
    d=pd.read_csv(O/'observations.csv')
    assert not d.duplicated(['sample']+ID+['fraction','keep']).any()
    assert not set(map(tuple,train[SEQ].values))&set(map(tuple,d[SEQ].values))
    assert ((d.groupby(SEQ)['sample'].nunique()<=1) | (d.groupby(SEQ)['sample'].agg(lambda x:set(x)=={'initial','natural'}))).all()
    denom=d.groupby(['sample','fraction']).returned.agg(['size','sum'])
    d=d[d.returned==1].copy()
    mask=(d.fraction==1)|(d.groupby(['sample']+ID+['fraction'])['keep'].transform('count')==2)
    d=d[mask].copy()
    a,b,c=roi.loc[d.air].to_numpy().T
    z=d.depth.values
    assert np.isfinite(z).all() and min(z)>0
    d['flag']=(z>c).astype(int)
    d['loss']=np.where(d.h0.isna(),np.nan,(d.h<.80*d.h0).astype(int))
    for key,depth in zip(COLUMNS,[z,b,np.clip(z,a,c),switch(z,a,b,c)]):
        d[key]=100*np.hypot(d.floor,d.ray_norm*(depth-d.z_best))
    assert np.allclose(d.loc[d.flag==1,'switch'],d.loc[d.flag==1,'constant'])
    assert np.allclose(d.loc[d.flag==0,'switch'],d.loc[d.flag==0,'clip'])
    records=[]
    byflight=[]
    def agg(g,sample,fraction,subset):
        image=g.groupby(ID)[COLUMNS].mean()
        flights=image.groupby(SEQ).mean()
        if subset=='all':
            byflight.append(flights.reset_index().assign(sample=sample,fraction=fraction,n=image.groupby(SEQ).size().values))
        r=dict(sample=sample,fraction=fraction,subset=subset,n=len(g),images=len(image),flights=len(flights),
               flags=int(g.flag.sum()),**flights.mean().to_dict())
        if subset=='all':
            r.update(planned=int(denom.loc[(sample,fraction),'size']),returned=int(denom.loc[(sample,fraction),'sum']))
        if sample!='natural':
            r.update(loss=int(g.loss.sum()),tp=int(((g.flag==1)&(g.loss==1)).sum()),
                     fp=int(((g.flag==1)&(g.loss==0)).sum()),disjoint=int(g.disjoint.sum()))
        rand=np.random.default_rng(27183).integers(len(flights),size=(20000,len(flights)))
        for m in COLUMNS[:-1]:
            diff=(flights[m]-flights['switch']).values
            lo,hi=np.percentile(diff[rand].mean(axis=1),[2.5,97.5])
            r.update({m+'_gain':diff.mean(),m+'_lo':lo,m+'_hi':hi,m+'_wins':int((diff>1e-8).sum()),m+'_ties':int((abs(diff)<=1e-8).sum())})
        records.append(r)
    for (s,f),g in d.groupby(['sample','fraction']):
        agg(g,s,f,'all')
        if s=='new':
            for ses,k in g.groupby(g.seq.str[:2]):agg(k,s,f,'session'+ses)
            if f<1:
                for keep,k in g.groupby('keep'):agg(k,s,f,keep)
    pd.concat(byflight).to_csv(O/'flights.csv',index=False)
    tab=pd.DataFrame.from_records(records)
    tab.to_csv(O/'summary.csv',index=False)
    cols=['sample','fraction','subset','images','flights','raw','constant','clip','switch','flags','loss','tp','disjoint','clip_gain','clip_lo','clip_hi','clip_wins']
    print(tab.query("subset=='all' or (sample=='new' and fraction==.5)")[cols].round(3).to_string(index=False))

if __name__=='__main__':
    O.mkdir(parents=True,exist_ok=True)
    arg=argparse.ArgumentParser()
    arg.add_argument('--from-images',action='store_true')
    opts=arg.parse_args()
    if opts.from_images:collect()
    evaluate()
