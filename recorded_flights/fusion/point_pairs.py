"""Pixel errors for all tracked positions, also when a point was marked invisible."""
from score_points import D,S,score,interval
import numpy as np
import pandas as pd
def run():
    idx=['air','seq','episode','arm','frame','view']
    r=pd.read_csv(S/'manifest.csv')[['episode','frame','air','seq','ref_u','ref_v']]
    q=pd.read_csv(S/'views.csv').query('frame==3')[['episode','u','v']]
    p=pd.read_csv(S/'panels.csv')[['view','loss','covers_box']]
    v=pd.read_csv(S/'scored_results.csv.gz')
    v=v[(v.backend=='gate') & (v.frame>=4)&(v.method.isin(['hold','flow']))]
    assert len(v)==351*5*2 and v.available.eq(100).all()
    a=v.pivot(index=idx,columns='method',values='pixel')
    for m in ['cotracker3','cowtracker2']:
        b=score(m,r,q,p).set_index(idx)
        assert b.index.is_unique and not len(a.index.symmetric_difference(b.index))
        a[m]=b.distance_px
    assert np.isfinite(a.values).all()
    a=a.reset_index()
    a['phase']=np.where(a.frame<=6,'during','after')
    out=[]
    for (arm,phase),t in a.groupby(['arm','phase']):
        f=t.groupby(['air','seq'])[['cotracker3','cowtracker2','flow','hold']].mean()
        assert len(f)==41
        for x,y in [('cowtracker2','cotracker3'),('flow','cowtracker2'),('flow','cotracker3'),('flow','hold')]:
            diff=f[x]-f[y]
            lo,hi=interval(diff.to_numpy())
            out.append([arm,phase,x,y,len(t),len(f),f[x].mean(),f[y].mean(),diff.mean(),lo,hi])
    d=pd.DataFrame(out,columns=['arm','stage','first','second','views','flights','first_px','second_px','difference_px','lo_px','hi_px'])
    d.to_csv(D/'results/point_pairs.csv',index=False,float_format='%.8f')
    print(d[d.arm=='wide'].round(3).to_string(index=False))
if __name__=='__main__':run()
