"""Sequence-level summaries. Primary condition is half span; bounds are pointwise."""
import numpy as np, pandas as pd,json
from pathlib import Path
O=Path(__file__).resolve().parent/'outputs'
d=pd.read_csv(O/'trial.csv',dtype={'seq':str})
keys=['air','seq']
x=keys+['idx']
assert not d.duplicated(x+['fraction','keep']).any()
orig=d[d.fraction==1]
c=d[d.fraction<1]
assert len(c)==6*244 and (c.groupby(x).size()==6).all() and d.returned.all()
eligible=c[x].drop_duplicates()
combined=pd.concat([orig.merge(eligible,on=x),c])
b=np.random.default_rng(117).integers(8,size=(20000,8))
records=[]
def evaluate(data,name):
    f=data.groupby(keys)[['mid','edge','mid_xyz','edge_xyz','mid_origin','edge_origin']].mean()
    assert len(f)==8
    row=dict(group=name,views=len(data),moved=int((data.extension!=0).sum()),**f.mean().to_dict())
    for label in ['', '_xyz','_origin']:
        delta=(f['mid'+label]-f['edge'+label]).to_numpy()
        lo,hi=np.percentile(delta[b].mean(axis=1),[2.5,97.5])
        row.update({'diff'+label:delta.mean(),'lo'+label:lo,'hi'+label:hi,'wins'+label:int((delta>0).sum())})
    records.append(row)
    f.to_csv(O/(name+'_by_flight.csv'))
for k,v in combined.groupby('fraction'):
    evaluate(v,'span'+str(int(100*k)))
evaluate(orig[orig.cross==1],'natural')
pd.DataFrame(records).to_csv(O/'summary.csv',index=False)
print(pd.DataFrame(records).round(3).to_string(index=False))
print(pd.read_csv(O/'span50_by_flight.csv').round(3).to_string(index=False))
print('by aspect effect')
print(c.groupby(['air','fraction'])[['mid','edge','mid_xyz','edge_xyz']].mean().round(2))
print('fit count',pd.read_csv(O/'fit.csv').groupby('air').size())
print('height, mask, error')
print(combined.groupby('fraction').agg({'edge':['mean','median','max'],'h':['min','median','max'],'edge_xyz':['median','max']}))
print(orig.loc[orig.cross==1].groupby(['side','vertical']).size())
print(pd.read_csv(O/'pose_diagnostics.csv').groupby(['air','cross']).agg({'floor':'mean','xyz':'mean','start':'sum'}))
