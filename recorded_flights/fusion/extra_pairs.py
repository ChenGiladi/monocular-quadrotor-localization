"""Extra paired contrasts from public prediction and flight-contrast functions."""
from pathlib import Path
import pandas as pd,numpy as np,sys
d=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(d/'fusion'))
from blend import ID,F,analyze,source,pol,contrast,CAM,DIST,threadpool_limits
from visibility import join_readings,panels
ctrl=pd.read_csv(d/'gate/internal/view_effects.csv.gz').query("fraction==1")
labels=join_readings(panels())
out=[]
with threadpool_limits(limits=1):
 for key in ['da2','dp2','jeveration']:
    train,x=source(key,'full')
    if key=='da2':
        main=pol.metrics(x,pol.fit(train),CAM,DIST)
    a,_=analyze(train,x,main)
    g=a[a.fraction==1].merge(ctrl[ID+['never','only_z','always','gate']],on=ID,validate='1:1').merge(labels,on=ID,how='left',validate='1:1')
    assert len(g)==723
    np.testing.assert_allclose(g.gate,g.separate)
    np.testing.assert_allclose(g.always,g['shape'])
    for name,sub in [('systematic',g[g.uniform==1]),('crossing',g[g.cross==1]),('visible',g[(g.R=='Y')&(g.S=='Y')])]:
        h=sub.groupby(F)[['never','only_z','gate','always','fusion']].mean()
        for a1,b in [('fusion','never'),('fusion','gate'),('fusion','always'),('only_z','never')]:
            out.append(dict(model=key,panel=name,n=len(sub),flights=len(h),comparison=a1+'-'+b,**contrast((h[a1]-h[b]).values)))
    print(key,flush=True)
a=pd.DataFrame(out)
a.to_csv(d/'fusion/results/extra_pairs.csv',index=False)
print(a.query("comparison=='fusion-never' or (comparison=='only_z-never' and model=='da2')")[['model','panel','comparison','diff','lo','hi']].round(4).to_string(index=False))

