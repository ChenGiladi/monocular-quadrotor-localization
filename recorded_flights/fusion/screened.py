"""Compare full depth models within the existing screened crossing groups."""
from blend import ROOT,ID,F,source,pol,CAM,DIST,analyze,contrast,threadpool_limits
from visibility import join_readings,panels
import pandas as pd
import numpy as np

def run():
    rows=[]
    labels=join_readings(panels())
    summary=pd.read_csv(ROOT/'results/full.csv')
    for k in ('da2','dp2','jeveration'):
        t,x=source(k,'full')
        base=pol.metrics(x,pol.fit(t),CAM,DIST)
        d,_=analyze(t,x,base)
        u=d[d.cross.eq(1)].merge(labels,on=ID,validate='1:1')
        assert len(u)==271
        a=u.R.eq('Y') & u.S.eq('Y')
        b=u.R.eq('N') & u.S.eq('N')
        assert a.sum()==86
        for name,v in [('all',u),('both_yes',u[a]),('both_no',u[b]),('remaining',u[~(a|b)])]:
            h=v.groupby(F)[['shape','joint','fusion','separate','map']].mean()
            if name=='all':
                r=summary[(summary.model==k)&(summary.panel=='crossing')&(summary.delta=='fusion-shape')].iloc[0]
                np.testing.assert_allclose(h.mean(),r[h.columns].to_numpy(float),rtol=1.e-9)
            for ctrl in ['shape','separate','joint']:
                e=h.fusion-h[ctrl]
                rows.append(dict(model=k,screen=name,n=len(v),flights=len(h),**h.mean().to_dict(),
                                 control=ctrl,**contrast(e.to_numpy())))
        print(k, [round(rows[-9][j],3) for j in ('fusion','shape','diff','lo','hi')],flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'results/screened.csv',index=False,float_format='%.10f')
if __name__=='__main__':
    with threadpool_limits(limits=1):run()

