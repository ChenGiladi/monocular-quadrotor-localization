"""Re-detect after each one-sided crop. Retain the historic rays only for cross-checks."""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import json
import prepare as p
from prepare import BASE,RAW,ROOT
import trial as t

def measure(r):
    air,seq,i=r['air'],r['seq'],int(r['idx'])
    v=t.lookup[air,seq]
    ref=t.optical(air,np.array(v['pos'][i]),v['quat'][i])
    rows=t.trial(r)
    for rec in rows:
        rec.update(ref_x=ref[0],ref_y=ref[1],ref_z=ref[2])
        if not rec['returned']:
            rec.update(low=np.nan,low_xyz=np.nan,delta=np.nan)
            continue
        mid,edge,z,dx=t.predict(rec,lower[air])
        assert np.isclose(t.score(mid,ref),rec['mid']) and np.isclose(z,rec['depth'])
        rec.update(low=t.score(edge,ref),low_xyz=t.score(edge,ref,z),delta=dx)
    return rows

def run():
    global lower
    rows=t.manifest(BASE/'manifest.csv')
    p.verify(rows)
    expected=p.select()
    p.obtain(expected,False)
    assert all({k:str(v) for k,v in a.items()}==b for a,b in zip(p.primary(expected),rows,strict=True))
    assert all({k:str(v) for k,v in a.items()}==b for a,b in zip(expected,t.manifest(BASE/'verified.csv'),strict=True))
    t.DATA=RAW
    t.lookup=t.read_archive()
    t.params=json.loads((ROOT/'outputs/calibration.json').read_text())
    cal=pd.read_csv(ROOT/'outputs/fit.csv')
    assert cal.groupby('air').size().to_dict()=={'mavic2':8,'phantom4':20}
    lower={}
    for air,g in cal.groupby('air'):
        for k in ['aspect','height']:
            np.testing.assert_allclose(t.params[air][k],g[k].median(),rtol=0,atol=1e-14)
        lower[air]=dict(t.params[air],aspect=g.aspect.quantile(.25))
    with ThreadPoolExecutor(max_workers=4) as pool:
        df=pd.DataFrame(row for rows0 in pool.map(measure,rows) for row in rows0)
    cols=pd.read_csv(ROOT/'outputs/follow_trial.csv',nrows=0).columns.to_list()
    df=df[cols+['ref_x','ref_y']]
    ids=['air','seq','idx']
    full=df[df.fraction==1]
    crop=df[df.fraction<1]
    eligible=full[(full.cross==0)&(full.clear==True)]
    assert len(full)==8*p.N and len(crop)==6*len(eligible)
    assert set(map(tuple,eligible[ids].values))==set(map(tuple,crop[ids].values))
    assert (crop.groupby(ids).size()==6).all()
    assert not df.duplicated(ids+['fraction','keep']).any()
    df.to_csv(BASE/'trial.csv',index=False)
    print('Full images',len(full),'cross',full.cross.sum(),'eligible',len(eligible),'trial rows',len(df))
    print('Detections',df.groupby('fraction').returned.agg(['size','sum']))
    print('Eligible per flight',eligible.groupby(['air','seq']).size().to_dict())

if __name__=='__main__':
    run()
