"""Check the paired flight contrasts using regenerated local results."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import pandas as pd
from math import isclose
D=Path(__file__).resolve().parent
O=D/'outputs'
K=['air','seq']
J=K+['idx']
for file,n,h in [('extended',480,'sha256'),('follow',464,'sha256'),('rgb/train_manifest',36,'JPEGImages_sha256'),('rgb/calibration_manifest',32,'JPEGImages_sha256')]:
    a=pd.read_csv(D/(file+'.csv'))
    assert len(a)==a[h].nunique()==n
    if file=='extended':images,flights=set(),set()
    panel=set(zip(a.air,a.seq))
    assert not images.intersection(a[h]) and not panel.intersection(flights)
    images.update(a[h]);flights.update(panel)
for file,group,seed,images,flights in [('trial.csv','edge',117,244,8),('follow_trial.csv','low',1414,414,29)]:
    d=pd.read_csv(O/file)
    assert d.returned.all() and not d.duplicated(J+['fraction','keep']).any()
    c=d.query('fraction < 1')
    assert (c.groupby(J).size()==6).all() and len(c)==images*6
    initial=flights==8
    tab=pd.read_csv(O/('summary.csv' if initial else 'follow_summary.csv')).set_index('group')
    for frac,a in c.groupby('fraction'):
        target=tab.loc[('span' if initial else 's')+str(int(100*frac))]
        g=a.groupby(J)[['mid',group,'mid_xyz',group+'_xyz']].mean().groupby(K).mean()
        assert len(g)==flights
        np.testing.assert_allclose(g.mean(),target[g.columns].astype(float),atol=1e-10)
        x=(g.mid-g[group]).to_numpy()
        selection=np.random.default_rng(seed).integers(len(x),size=(20000,len(x)))
        limits=np.percentile(x[selection].mean(axis=1),[2.5,97.5])
        prefix='' if initial else group+'_'
        np.testing.assert_allclose(limits,[target[prefix+'lo'],target[prefix+'hi']],atol=1e-10)
        assert (x>0).sum()==target[prefix+'wins']
        print(f'{flights:2} flights, span {frac:.2f}, point-to-ray cm: {g.mid.mean():.2f} to {g[group].mean():.2f}, difference {x.mean():.2f}, bounds {limits.round(2)}, {(x>0).sum()} improved')
    if initial and not (D/'rgb/visual_crossings.csv').is_file():
        print('Skipped manual visual ratings (not supplied).')
    elif initial:
        v=pd.read_csv(D/'rgb/visual_crossings.csv')
        a=d.query('fraction==1 and cross==1').merge(v,on=J,validate='1:1')
        assert len(a)==236 and a.visual.value_counts().to_dict()=={'yes':148,'no':66,'uncertain':22}
        np.testing.assert_allclose(a.query('visual=="yes"').groupby(K)[['mid','edge']].mean().mean(),[18.16,16.48],atol=.005)
p=pd.read_csv(O/'pose_diagnostics.csv')
assert len(p)==4955 and p.start.sum()==25
np.testing.assert_allclose(p.xyz**2,p.floor**2+p.along**2,atol=1e-7)
b=pd.read_csv(D/'dpj/outputs/height_check.csv').query('fraction==0.5').iloc[0]
assert b.paired_camera_frames==6018
np.testing.assert_allclose(b[['full_error_cm','cut_error_cm','full_depth_cut_ray_error_cm']].to_numpy(float),[42.69,115.36,43.95],atol=.005)
print('Paired scoring, split identities, projected boundaries, pose decomposition and depth control passed.')
