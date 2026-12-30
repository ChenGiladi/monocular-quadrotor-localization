"""Freeze single-view weights before predicting temporal observations."""
from blend import ROOT,fit,predict,source,pol,threadpool_limits
from map_features import COLS,features
import numpy as np,pandas as pd,sys
from pathlib import Path
def supply(src,model,tag):
    maps=np.load(src/(tag+'.npy'),mmap_mode='r')
    masks=np.load(src/'mask.npy',mmap_mode='r')
    views=pd.read_csv(src/'views.csv')
    key='view'
    if tag.endswith('w4'):
        key='stream'
        views=views.iloc[pd.read_csv(src/'streams.csv').view.to_numpy()].reset_index(drop=True)
        views[key]=views.index
    assert len(views)==len(maps) and (views[key]==views.index).all()
    v=views.loc[views.returned==1].copy()
    vv=pd.DataFrame([features(maps[i],masks[j]) for i,j in zip(v.index,v.view)],columns=COLS,index=v.index)
    assert np.isfinite(vv.values).all()
    v=pol.annotate(pd.concat([v,vv],axis=1))
    u,r,z,a=predict(v,model)
    for kind,d in [('fusion',z[:,4]),('native',v.q50.to_numpy())]:
        assert (d>0).all()
        out=pd.DataFrame({key:v[key].to_numpy(),'u':u,'v':v.v.to_numpy(),'z':d})
        out.to_csv(src/(tag+'_'+kind+'.csv'),index=False)
        print(tag,kind,len(out),'of',len(views),flush=True)
if __name__=='__main__':
    src=ROOT/'track/internal'
    import os
    if os.environ.get('FIRST_WINDOW'):src=src/'rank1'
    with threadpool_limits(limits=1):
        for name in sorted(set(k.split('w4')[0] for k in sys.argv[1:])):
            t,_=source(name,'full')
            model=fit(t)
            for tag in sys.argv[1:]:
                if tag.startswith(name):supply(src,model,tag)
