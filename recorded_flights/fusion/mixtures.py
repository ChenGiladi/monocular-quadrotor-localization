"""Hypothetical composition effects. Regenerate gate/internal/view_effects.csv.gz first."""
from pathlib import Path
import numpy as np
import pandas as pd
here=Path(__file__).resolve().parent
d=pd.read_csv(here.parent/'gate/internal/view_effects.csv.gz')
cfg=['never','only_z','always','gate']
ix=['air','seq']
out=[]
def mix(name,left,right):
    idx=left.index.intersection(right.index)
    a=left.loc[idx].to_numpy()
    b=right.loc[idx].to_numpy()
    assert len(a)==(41 if name=='simulated_cuts' else 20)
    ids=np.random.default_rng(301226).integers(len(a),size=(20000,len(a)))
    for p in (0,.05,.10,.25,.50,.75,1):
        err=a*(1-p)+b*p
        for i in (1,2,3):
            diff=err[:,i]-err[:,0]
            lo,hi=np.quantile(diff[ids].mean(axis=1),[.025,.975])
            out.append([name,p,len(a),cfg[i],err[:,0].mean(),err[:,i].mean(),diff.mean(),lo,hi])
s=d[(d.fraction==1)&(d.uniform==1)]
assert len(s)==492 and s.cross.sum()==40
mix('systematic',*[s[s.cross==i].groupby(ix)[cfg].mean() for i in (0,1)])
t=d[d.cross==0]
v=t.groupby(ix+['idx','fraction'])[cfg].mean().reset_index()
v=v[v.groupby(ix+['idx']).fraction.transform('size')==4]
assert len(v)==451*4
mix('simulated_cuts',*[v[selected].groupby(ix)[cfg].mean() for selected in (v.fraction==1,v.fraction<1)])
ids=s[s.cross==1].groupby(ix).size().index
sides=[v[selected].groupby(ix)[cfg].mean() for selected in (v.fraction==1,v.fraction<1)]
assert len(ids)==20 and all(ids.isin(w.index).all() for w in sides)
mix('same_flight_cuts',*[w.loc[ids] for w in sides])
r=pd.DataFrame(out,columns=['panel','p','flights','method','neither_cm','error_cm','difference_cm','lo_cm','hi_cm'])
print(r[r.method=='only_z'].round(3).to_string(index=False))
assert np.isclose(r[(r.panel=='simulated_cuts')&(r.p==.75)&(r.method=='only_z')].iloc[0].error_cm,43.690614211438955,atol=1e-8,rtol=0)
r.to_csv(here/'results/mixtures.csv',index=False,float_format='%.10f')

