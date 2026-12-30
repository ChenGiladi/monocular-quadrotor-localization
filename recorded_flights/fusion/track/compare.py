"""Compare sensor backends on exactly matched observations and time streams."""
from pathlib import Path
import argparse
import numpy as np,pandas as pd
from score import PRIVATE,HERE,F,KEY,intervals,strata
METRICS=['available','within50','cap100','xyz_cm','depth_cm','pixel']
def run(src,dest,inputs):
    d=pd.concat([pd.read_csv(src/('scored_'+name+'.csv.gz')) for name in inputs],ignore_index=True)
    models=set(d.backend)
    pairs=[]
    for name in sorted(models):
        if name in ['gate','nominal','blind']:continue
        pairs.append((name,'gate'))
        for old,new in [('dp2w4','dp2'),('_fusion','_native')]:
            if old in name and name.replace(old,new) in models:
                pairs.append((name,name.replace(old,new)))
    if 'blind' in models:pairs.append(('blind','gate'))
    if 'nominal' in models:pairs.append(('nominal','gate'))
    out=[]
    for (arm,method),g in d[d.method.isin(['flow','single','hold','motion'])].groupby(['arm','method']):
        table={name:dict(strata(sub)) for name,sub in g.groupby('backend')}
        for a,b in pairs:
            if a not in table or b not in table:continue
            for phase in ['during','strict','recovery']:
                if phase not in table[a]:continue
                u,v=[table[name][phase].set_index(F+KEY)[METRICS].sort_index() for name in [a,b]]
                assert u.index.equals(v.index) and u.index.is_unique
                for ss,terms in [('all_attempts',METRICS[:3]),('both_returned',METRICS[3:])]:
                    ok=(u[terms]+v[terms]).notna().all(axis=1)
                    if not ok.any():continue
                    x,y=[t.loc[ok,terms].groupby(level=F).mean() for t in [u,v]]
                    bounds=intervals(x-y)
                    for m in terms:
                        lo,hi=bounds[m]
                        out.append(dict(arm=arm,phase=phase,method=method,backend=a,base=b,metric=m,
                            support=ss,n=ok.sum(),flights=len(x),mean=x[m].mean(),base_mean=y[m].mean(),
                            delta=(x[m]-y[m]).mean(),lo=lo,hi=hi))
    dest.mkdir(exist_ok=True)
    z=pd.DataFrame(out)
    z.to_csv(dest/'backend_pairs.csv',index=False,float_format='%.9g')
    print('backend contrasts',len(z),sorted(models))
    print(z[(z.phase=='strict')&(z.method=='flow')&(z.metric=='xyz_cm')].round(2).to_string(index=False))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rank',type=int,default=3)
    p.add_argument('--dest',default='depth_results')
    p.add_argument('--inputs',nargs='+',default=['results','depth_results'])
    args=p.parse_args()
    assert args.dest.isidentifier() and all(v.isidentifier() for v in args.inputs)
    root=PRIVATE if args.rank==3 else PRIVATE/f'rank{args.rank}'
    run(root,(HERE if args.rank==3 else root)/args.dest,args.inputs)
