"""Audit controlled views and CTU PnP replay. Run from this directory, optionally --raw."""
from pathlib import Path
import argparse,itertools,json,sys,tarfile
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
ID=['air','seq','idx']
FLT=ID[:2]
KEY=ID+['fraction','keep']

def read(name):
    d=pd.read_csv(HERE/(name+'.csv'))
    trial=pd.read_csv(ROOT/'outputs/trial.csv')
    assert not d.duplicated(KEY).any() and len(d)==1708
    assert d.status.isin(['ok','miss','failed']).all()
    assert (d.status.eq('ok')==np.isfinite(d.cm)).all()
    test=trial.query('fraction!=1')
    assert len(test)==1464 and len(test.merge(d,on=KEY,validate='1:1'))==1464
    assert len(d.groupby(FLT))==8
    t=trial.query('fraction==1 and uniform==1 and clear==True and cross==0')
    assert len(t)==244
    t=t[ID+['w','u','ref_z']].merge(pd.read_csv(ROOT/'ends/first_refs.csv'),on=ID,validate='1:1')
    s=d.merge(t,on=ID,validate='m:1')
    assert len(s)==len(d)
    x0=np.rint(s.u-(s.w-1)/2)
    w=np.ceil(s.w*s.fraction)
    assert np.all(s.lo==np.where(s.keep=='right',x0+s.w-w,0))
    assert np.all(s.hi==np.where(s.keep=='left',x0+w,1920))
    manual=100*np.linalg.norm(s[['x_m','y_m','z_m']].values-s[['ref_x','ref_y','ref_z']].values,axis=1)
    np.testing.assert_allclose(s.cm,manual,atol=1e-9,equal_nan=True)
    return d

def score(d,name):
    rows=[]
    for frac,g in d.groupby('fraction',sort=False):
        counts=(1 if frac==1. else 2)
        for mode,valid in [('finite',g.status.eq('ok')),('in_front',g.status.eq('ok') & g.z_m.gt(0))]:
            ok=g[valid]
            matched=ok[ok.groupby(ID).cm.transform('count')==counts]
            imgs=matched.groupby(ID).cm.mean()
            values=imgs.groupby(FLT).mean()
            assert len(values)==8
            result=dict(preprocess=name,mode=mode,fraction=frac,planned=len(g),ok=len(ok),
                        left=sum(ok.keep=='left'),right=sum(ok.keep=='right'),
                        misses=sum(g.status=='miss'),failures=sum(g.status=='failed'),
                        nonpositive=sum(g.z_m<=0),matched_views=len(matched),images=len(imgs),
                        flights=len(values),mean_cm=values.mean(),max_cm=matched.cm.max())
            rows.append(result)
    return rows

def original(d,raw):
    x=d[d.fraction==1]
    full=x.merge(pd.read_csv(ROOT/'outputs/pose_diagnostics.csv'),on=ID,validate='1:1')
    assert len(full)==244 and full.status.eq('ok').all()
    dif=(full.cm-full.xyz).abs()
    print('Intact absolute error difference (cm), median/p95/max',np.percentile(dif,[50,95,100]))
    if raw:
        sys.path.insert(0,str(ROOT))
        import trial as t
        with tarfile.open(t.CTU/'internal/data_and_runs.tar.gz') as ar:
            for air,flights in full.groupby('air'):
                v=json.load(ar.extractfile(f'data/{air}_test/test.json'))
                split={z['orig_session']+'/'+z['orig_sequence']:z for z in v.values()}
                original={Path(l.strip()).parent.as_posix().split('JPEGImages/')[-1] for l in (t.RAW/air/'test.txt').read_text().splitlines() if l.strip()}
                assert set(flights.seq)<=set(split) & original
        lookup=t.read_archive()
        vals=[]
        for r in full.itertuples():
            v=lookup[r.air,r.seq]
            src=t.optical(r.air,np.array(v['pnp_pos'][r.idx]),v['pnp_q'][r.idx])
            pred=np.array([r.x_m,r.y_m,r.z_m])
            ref=t.optical(r.air,np.array(v['pos'][r.idx]),v['quat'][r.idx])
            assert np.isclose(100*np.linalg.norm(ref-src),r.xyz,atol=1e-8)
            vals.append(100*np.linalg.norm(pred-src))
        print('Intact center displacement (cm), median/p95/max',np.percentile(vals,[50,95,100]))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--raw',action='store_true')
    opts=parser.parse_args()
    obs=read('observed')
    other=read('unpadded')
    strongest=read('strongest')
    original(obs,opts.raw)
    merged=obs.merge(strongest,on=KEY,validate='1:1',suffixes=('_standard','_strongest'))
    assert (merged.status_standard==merged.status_strongest).all()
    assert (merged.confidence_strongest>=merged.confidence_standard-1e-6).all()
    changed=~np.isclose(merged.cm_standard,merged.cm_strongest,atol=1e-6,equal_nan=True)
    print('Changed strongest-case errors by fraction',merged[changed].groupby('fraction').size().to_dict())
    a=obs[obs.fraction==1]
    b=other[other.fraction==1]
    np.testing.assert_allclose(a.cm,b.cm,atol=1e-6)
    summary=pd.DataFrame(score(obs,'fixed')+score(other,'native')+score(strongest,'strongest'))
    summary.to_csv(HERE/'comparison.csv',index=False)
    print(summary[['preprocess','mode','fraction','ok','left','right','nonpositive','images','mean_cm']].to_string(index=False))

