"""Apply the original fixed-camera observer and locked calibration to unused Mavic 2 flights.
All input photographs receive a full-frame row. Eligible photographs receive six further rows.
No test pose or full-frame box enters a cropped detection.
"""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import cv2
import json
import prepare as p
import trial as t
from prepare import si, RAW, BASE, ROOT, MODEL

@lru_cache(None)
def background(air,ses):
    assert air==MODEL and ses in ('01','02')
    x=cv2.imread(str(BASE/'internal'/f'bg_mavic2_{ses}.png'))
    assert x.shape==(1080,1920,3)
    return x

def measure(r):
    i=int(r['idx'])
    v=t.lookup[MODEL,r['seq']]
    xyz=np.asarray(v['pos'][i],float)
    quat=np.asarray(v['quat'][i],float)
    pts=si.project(MODEL,xyz[None,:],quat[None,:])[0,1:]
    ref=t.optical(MODEL,xyz,quat)
    r=dict(r,cross=int(((pts<0)|(pts>=[1920,1080])).any()))
    rows=t.trial(r)
    for row in rows:
        row.update(ref_z=ref[2],ref_x=ref[0],ref_y=ref[1])
        if not row['returned']:
            row.update(low=np.nan,low_xyz=np.nan,delta=np.nan)
            continue
        mid,edge,z,dx=t.predict(row,lower)
        assert np.isclose(t.score(mid,ref),row['mid']) and np.isclose(z,row['depth'])
        row.update(low=t.score(edge,ref),low_xyz=t.score(edge,ref,z),delta=dx)
    return rows

if __name__=='__main__':
    test=t.manifest(BASE/'fresh.csv')
    donor=t.manifest(BASE/'donors.csv')
    original=p.select()
    assert len(test)==272 and len(donor)==18
    for rec,expected in zip(donor+test,original,strict=True):
        for field in ('air','seq','idx','file','uniform'):
            assert rec[field]==str(expected[field])
        rec['uniform']=int(rec['uniform'])
        rec['max_abs']=float(rec['max_abs'])
        assert si.sha((RAW/MODEL/'labels'/rec['file']).with_suffix('.txt').read_bytes())==rec['label_sha']
    p.disjoint(test+donor)
    p.backgrounds(donor)
    t.DATA=RAW
    t.background=background
    t.lookup=t.read_archive()
    t.params=json.loads((ROOT/'outputs/calibration.json').read_text())
    cal=pd.read_csv(ROOT/'outputs/fit.csv')
    cal=cal[cal.air==MODEL]
    assert len(cal)==8 and cal.seq.str.startswith('03/').all()
    for k in ('aspect','height'):
        assert np.isclose(t.params[MODEL][k],cal[k].median(),atol=1e-14,rtol=0)
    lower=dict(t.params[MODEL],aspect=1.3999009993541587)
    assert np.isclose(lower['aspect'],cal.aspect.quantile(.25),atol=1e-14,rtol=0)
    with ThreadPoolExecutor(max_workers=4) as ex:
        df=pd.DataFrame(r for rows in ex.map(measure,test) for r in rows)
    legacy=pd.read_csv(ROOT/'outputs/follow_trial.csv',nrows=0).columns.to_list()
    df=df[legacy+['ref_x','ref_y']]
    full=df[df.fraction==1]
    cropped=df[df.fraction<1]
    eligible=full[(full.cross==0)&(full.clear==True)]
    ids=['air','seq','idx']
    assert len(full)==272 and len(cropped)==6*len(eligible)
    assert not df.duplicated(ids+['fraction','keep']).any()
    assert (cropped.groupby(ids).size()==6).all()
    df.to_csv(BASE/'fresh_trial.csv',index=False)
    print('Full',len(full),'cross',full.cross.sum(),'interior eligible',len(eligible),
          'eligible flights',eligible.seq.nunique(),'total rows',len(df))
    print('Missing counts',df[~df.returned].groupby(['fraction','keep']).size().to_dict())
    print('Original vs cropped coverage',df.groupby(['fraction'])['returned'].agg(['size','sum']))
    print('Eligible by session',eligible.groupby(eligible.seq.str[:2]).size().to_dict())
    print('Minimum per flight',eligible.groupby('seq').size().min())

