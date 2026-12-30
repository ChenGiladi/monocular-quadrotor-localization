"""Aggregate matched pose controls on a common evaluation set for each row."""
import pandas as pd, numpy as np
from train import O,K,F
from summary import complete,contrast
def make():
    d=pd.read_csv(O/'measurements.csv.gz').query("group=='session' and fit=='omit'")
    b=pd.read_csv(O/'boundary.csv.gz')
    nat=b[b.group=='natural']
    assert len(nat)==236
    groups=[('additional',d[d.fraction==f]) for f in [1,.75,.50,.25]]
    groups.extend([('origin',b[b.group=='session']),('boundary',nat),('visual',nat[nat.visual=='yes'])])
    results=[];flights=[]
    for tag,g in groups:
        if not len(g):continue
        keys=['raw','raw_cap','trained','trained_cap','sil','raw_floor','trained_floor','sil_floor']
        n,a=complete(g,keys)
        info=dict(panel=tag,width=g.fraction.iloc[0],attempted=len(g),miss=sum(g.scale<0),
            original=g.raw.count(),adapted=g.trained.count(),mask=g.sil.count(),pairs=n,flights=len(a))
        for x,y in [('trained','raw'),('trained','raw_cap'),('trained_cap','raw_cap'),('trained_cap','sil'),('trained','sil'),
                ('trained_floor','raw_floor'),('trained_floor','sil_floor'),('raw_cap','raw'),('trained_cap','trained')]:
            results.append(dict(**info,**a.mean().to_dict(),delta=x+'-'+y,**contrast(a[x]-a[y])))
        if tag=='additional' and info['width']==.5:
            a=a.reset_index()
            a['flight_group']=a.air+'_'+a.seq.str.replace('/','_',regex=False)
            a['ray_diff']=a.trained_floor-a.raw_floor
            a['position_diff']=a.trained-a.sil
            flights.append(a.drop(columns=F))
    pd.DataFrame(results).to_csv(O/'controls.csv',index=False)
    pd.concat(flights).to_csv(O/'flight_effects.csv',index=False)
    ext=pd.read_csv(O/'angles.csv.gz')
    result=[]
    for (air,f),g in ext.groupby(['air','fraction']):
        counts=g.groupby(['seq','idx'])[['raw','trained','sil']].count()
        result.append(dict(air=air,width=f,originals=len(counts),**(counts==(1 if f==1 else 2)).sum().to_dict()))
    pd.DataFrame(result).to_csv(O/'complete.csv',index=False)
if __name__=='__main__':make()

