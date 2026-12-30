"""Image-plane error to the projected reference center. Trackers are retrospective."""
from pathlib import Path
import numpy as np,pandas as pd,sys
D=Path(__file__).resolve().parent
A=D/'internal/points'
S=D/'track/internal'
def interval(x):
    rng=np.random.default_rng(301226)
    return np.percentile(x[rng.integers(len(x),size=(20000,len(x)))].mean(1),[2.5,97.5])
def score(k,ref,views,panels):
    q=pd.read_csv(A/(k+'_tracks.csv'))
    assert len(q)==351*6 and not q.duplicated(['episode','arm','frame']).any()
    q=q.merge(ref,on=['episode','frame'],validate='m:1')
    q=q.merge(panels,on='view',how='left',validate='m:1')
    q=q.merge(views,on='episode',validate='m:1',suffixes=('','_init'))
    for a in 'uv':
        np.testing.assert_allclose(q['query_'+a],q[a+'_init'])
    q['distance_px']=np.hypot(q.u-q.ref_u,q.v-q.ref_v)
    q['held_px']=np.hypot(q.query_u-q.ref_u,q.query_v-q.ref_v)
    q['always']=q.distance_px-q.held_px
    q['visible_px']=q.distance_px.where(q.visible==1)
    q=q[q.frame>=4].copy()
    q['stage']=np.where(q.frame<=6,'interior','after')
    q['video']=k
    return q
def run(keys):
    ref=pd.read_csv(S/'manifest.csv')[['episode','frame','air','seq','ref_u','ref_v']]
    views=pd.read_csv(S/'views.csv').query('frame==3')[['episode','u','v']]
    panels=pd.read_csv(S/'panels.csv')[['view','loss','covers_box']]
    data=pd.concat([score(k,ref,views,panels) for k in keys])
    res=[]
    for (k,arm,stage),block in data.groupby(['video','arm','stage']):
        for part,d in [('all',block),('entire_box',block[block.covers_box==1])]:
            if not len(d):continue
            f=d.groupby(['air','seq'])[['distance_px','held_px','always','visible_px']].mean()
            a,b=interval(f.always.to_numpy())
            res.append(dict(model=k,arm=arm,stage=stage,subset=part,flights=len(f),episodes=d.episode.nunique(),total=len(d),visible=d.visible.sum(),
                            px=f.distance_px.mean(),held=f.held_px.mean(),diff=f.always.mean(),lo=a,hi=b,visible_px=f.visible_px.mean(),visible_flights=f.visible_px.notna().sum()))
    df=pd.DataFrame(res)
    print(df.query('arm=="wide"').round(2).to_string(index=False))
    df.to_csv(D/'results/points.csv',index=False,float_format='%.8f')
if __name__=='__main__':run(sys.argv[1:])
