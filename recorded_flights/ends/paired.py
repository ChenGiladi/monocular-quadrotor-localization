"""Same-image evaluation of released keypoint models with crop-dependent predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
D=Path(__file__).resolve().parent
F=['air','seq']
I=F+['idx']
K=I+['fraction','keep']
def trial(kind):
    q=pd.read_csv(D/'pnp'/(kind+'.csv'))
    v=pd.read_csv(D/'scores/predictions.csv.gz').query("sample=='first'")
    a=v.merge(q,on=K,how='inner',validate='1:1')
    assert len(q)==len(v)==len(a)==1708
    assert np.array_equal(a.status=='ok',np.isfinite(a.cm))
    refs=pd.read_csv(D/'first_refs.csv')
    t=pd.read_csv(D.parent/'outputs/trial.csv')[I+['ref_z']].drop_duplicates()
    a=a.merge(refs,on=I,validate='many_to_one').merge(t,on=I,validate='many_to_one')
    xyz=a[['x_m','y_m','z_m']].values
    ref=a[['ref_x','ref_y','ref_z']].values
    np.testing.assert_allclose(100*np.linalg.norm(xyz-ref,axis=1),a.cm)
    # For sensitivity, carry the earlier depth prior over to the learned pose ray.
    l,_,h=pd.read_csv(D.parent/'height/scores/calibration.csv',index_col=0).loc[a.air].values.T
    bounded=xyz*(np.clip(xyz[:,2],l,h)/xyz[:,2])[:,None]
    a['cap']=100*np.linalg.norm(bounded-ref,axis=1)
    results=[]
    fplots=[]
    for frac,g in a.groupby('fraction'):
        k=1 if frac==1 else 2
        for mode in ['finite','positive']:
            ok=g.status=='ok'
            if mode=='positive':ok=ok&(g.z_m>0)
            r=g[ok].copy()
            r=r[r.groupby(I).cm.transform('size')==k]
            cols=['cm','box','global','ends']+(['cap'] if mode=='positive' else [])
            im=r.groupby(I)[cols].mean()
            f=im.groupby(F).mean()
            fplots.append(f.reset_index().assign(kind=kind,mode=mode,fraction=frac))
            z=dict(kind=kind,mode=mode,fraction=frac,n=len(g),returned=ok.sum(),behind=(g.z_m<=0).sum(),
                matched=len(im),flights=len(f),**f.mean().to_dict())
            b=np.random.default_rng(31207).integers(len(f),size=(20000,len(f)))
            for m in cols:
                z[m+'_median']=r[m].median()
                z[m+'_q95']=r[m].quantile(.95)
                z[m+'_over44']=(r[m]>44).sum()
                z[m+'_max']=r[m].max()
                diff=(f[m]-f.ends).values
                z[m+'_gain']=diff.mean()
                z[m+'_wins']=(diff>0).sum()
                z[m+'_lo'],z[m+'_hi']=np.percentile(diff[b].mean(axis=1),[2.5,97.5])
            results.append(z)
    return pd.DataFrame(results),pd.concat(fplots)
if __name__=='__main__':
    p=[trial(k) for k in ['observed','unpadded'] if (D/'pnp'/(k+'.csv')).exists()]
    scores=pd.concat([s[0] for s in p])
    scores.to_csv(D/'scores/paired.csv',index=False)
    pd.concat([s[1] for s in p]).to_csv(D/'scores/paired_flights.csv',index=False)
    print(scores[['kind','mode','fraction','returned','behind','matched','cm','box','global','ends','cap','cm_median','ends_median','cm_gain','cm_lo','cm_hi','cm_wins']].round(3).to_string(index=False))

