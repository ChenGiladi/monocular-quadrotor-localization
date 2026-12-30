"""Compare fusion against its exact all-crop geometry branch on common tracking histories."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from score import PRIVATE,HERE,ROOT,reference,metrics,F,KEY,intervals,strata
from track import runone,input_data
import policy
def shape(g):
    train=pd.read_csv(ROOT/'gate/measured.csv.gz')
    train=policy.complete(policy.annotate(train[train.role=='fit']))
    assert len(train)==4487 and train.groupby(F).ngroups==46
    assert set(zip(train.air,train.seq)).isdisjoint(zip(g.air,g.seq))
    intact=train[train.fraction==1]
    aspect=(intact.w/intact.h).groupby(intact.air).quantile(.25)
    model=policy.tree(train,policy.FULL,train.ref_z)
    v=g[g.returned==1][['view','air','u','v','w','h','side',*policy.SHAPE]].copy()
    v=policy.horizontal(policy.annotate(v),v.air.map(aspect))
    z=model.predict(v[policy.FULL])
    out=pd.DataFrame(dict(view=v.view.to_numpy(),u=v.u1.to_numpy(),v=v.v.to_numpy(),z=z))
    n=0
    for name in ['da2_fusion','dp2_fusion']:
        f=PRIVATE/(name+'.csv')
        if f.exists():
            e=pd.read_csv(f)
            np.testing.assert_allclose(out[['view','u','v']],e[['view','u','v']],atol=1.e-10)
            n+=1
    print('matched image coordinates with',n,'single-view fusion backends',flush=True)
    return out
def main():
    v=input_data(PRIVATE,True)
    obs=shape(v)
    obs.to_csv(PRIVATE/'shape.csv',index=False)
    p=runone(PRIVATE,v,'shape',obs)
    m=metrics(p,reference(PRIVATE))
    d=pd.read_csv(PRIVATE/'scored_depth_results.csv.gz')
    keys=F+KEY
    rows=[]
    for (arm,method),q in m.groupby(['arm','method']):
        z=d[(d.arm==arm)&(d.method==method)&d.backend.str.endswith('_fusion')]
        s=dict(strata(q))
        cols=['xyz_cm','depth_cm','within50','cap100','available']
        for backend,t in z.groupby('backend'):
            r=dict(strata(t))
            for phase in ['during','strict','recovery']:
                if phase not in s:continue
                a=r[phase].set_index(keys).sort_index()
                b=s[phase].set_index(keys).sort_index()
                assert a.index.equals(b.index)
                np.testing.assert_allclose(a[['u','v','accepted']],b[['u','v','accepted']],equal_nan=True,atol=1.e-10)
                for terms in [cols[:2],cols[2:]]:
                    common=(a[terms]+b[terms]).notna().all(axis=1)
                    left=a.loc[common,terms].groupby(level=F).mean()
                    right=b.loc[common,terms].groupby(level=F).mean()
                    delta=left-right
                    bounds=intervals(delta)
                    for term in terms:
                        lo,hi=bounds[term]
                        rows.append(dict(backend=backend,base='shape',arm=arm,phase=phase,method=method,
                          metric=term,n=common.sum(),flights=len(delta),mean=left[term].mean(),base_mean=right[term].mean(),
                          delta=delta[term].mean(),lo=lo,hi=hi))
    out=pd.DataFrame(rows)
    assert set(out.backend)=={'dp2w4_fusion','dp2_fusion','da2_fusion'}
    out.to_csv(HERE/'depth_results/shape_pairs.csv',index=False,float_format='%.9g')
    print(out[(out.metric=='xyz_cm')&(out.method=='flow')].round(3).to_string(index=False),flush=True)
if __name__=='__main__':main()
