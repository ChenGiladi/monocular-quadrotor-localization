"""Descriptive sensitivity to reference, direction, observed height and ranges. No refitting on test."""
from trial import *
from pathlib import Path
O=OUT
k=['air','seq']
idk=k+['idx']
df=pd.read_csv(O/'trial.csv')
if not (HERE/'rgb/visual_crossings.csv').is_file():
    print('Skipped manual visual ratings (not supplied).')
else:
    nat=df.query("fraction==1 and cross==1").merge(pd.read_csv(HERE/'rgb/visual_crossings.csv'),on=idk,validate='1:1')
    assert len(nat)==236
    print('visual')
    print(nat.groupby(['visual']+k)[['mid','edge','mid_xyz','edge_xyz']].mean().groupby('visual').mean())
out=[]
look=read_archive()
def point(a,s,i):
    v=look[a,s]
    return optical(a,np.array(v['pos'][i]),v['quat'][i])
par=json.loads((O/'calibration.json').read_text())
fit=pd.read_csv(O/'fit.csv')
zfit={a:np.percentile([point(a,r.seq,r.idx)[2] for r in g.itertuples()],[5,50,95]) for a,g in fit.groupby('air')}
print(zfit)
for label,data in [('initial',df),('follow',pd.read_csv(O/'follow_trial.csv'))]:
    z0=data[data.fraction==1].set_index(idk)[['depth','h']].to_dict('index')
    cut=data[data.fraction<1].copy()
    res=[]
    for r in cut.itertuples():
        q=point(r.air,r.seq,r.idx)
        raw=z0[r.air,r.seq,r.idx]
        dx=r.delta if label=='follow' else r.extension
        d=ray(r.u+dx,r.v)
        l,m,h=zfit[r.air]
        ref=score(d,q,r.depth)
        assert abs(ref-(r.low_xyz if label=='follow' else r.edge_xyz))<1e-6
        res.append(dict(air=r.air,seq=r.seq,idx=r.idx,fraction=r.fraction,keep=r.keep,
            below80=int(r.h<.8*raw['h']),floor_mid=r.mid,floor_adj=score(d,q),
            height=ref,fixed=score(d,q,m),bounded=score(d,q,np.clip(r.depth,l,h)),
            restore=score(d,q,raw['depth'])))
    z=pd.DataFrame(res)
    z.to_csv(O/f'{label}_sensitivity.csv',index=False)
    for side,w in [('both',z),('left',z[z.keep=='left']),('right',z[z.keep=='right'])]:
        a=w.drop(columns=['keep','idx']).groupby(['fraction']+k).mean().groupby('fraction').mean().reset_index()
        a['sample']=label
        a['side']=side
        out.append(a)
tab=pd.concat(out)
tab.to_csv(O/'mechanism.csv',index=False)
print(tab.query('fraction==.5 or side=="both"').round(3).to_string(index=False))
for sample in ['follow','extended']:
    v=pd.read_csv(HERE/('follow.csv' if sample=='follow' else 'validated.csv'))
    print(sample,'stamp diff',len(v[v.dt_labels!=0]))
print('median model check')
allset=pd.concat([pd.read_csv(HERE/f) for f in ['extended.csv','follow.csv']])
print(len(allset),allset.sha256.nunique())
for f in ['rgb/train_manifest.csv','rgb/calibration_manifest.csv']:
    assert not set(pd.read_csv(HERE/f).JPEGImages_sha256)&set(allset.sha256)
print('uniform pilot vs main shared',len(set(pd.read_csv(HERE/'rgb/manifest.csv').query('sample=="uniform"').JPEGImages_sha256)&set(allset.sha256)))
