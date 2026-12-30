"""Cross-fitted, bounded position blending with shared inputs and held-out flight scoring."""
import os,sys
from pathlib import Path
import numpy as np,pandas as pd,cv2
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from map_features import COLS,ROOT
from prepare import ordered,ID
sys.path.insert(0,str(ROOT.parent/'gate'))
import policy as pol
from evaluate import contrast
from controls import CAM,DIST
F=ID[:2]
MAP=COLS+['mavic']
G=pol.FULL
AUX=['zg0','zj','step','gap','mag','relative','tau']
PRED=['shape','map','joint','half','fusion','separate']
def forest():
    return ExtraTreesRegressor(n_estimators=256,min_samples_leaf=5,max_features=1.,random_state=31207,n_jobs=1)
def train(x,cols):
    return forest().fit(x[cols],x.ref_z,sample_weight=pol.weigh(x))
def prior(x):
    a=x[x.fraction==1]
    return (a.w/a.h).groupby(a.air).quantile(.25)
def fit_base(x):
    return (prior(x),train(x,G),train(x,G+COLS))
def components(x,pair):
    aspect,geo,joint=pair
    h=pol.horizontal(x,x.air.map(aspect))
    h['zg0']=geo.predict(h[G])
    h['zj']=joint.predict(h[G+COLS])
    h['gap']=h.zj-h.zg0
    h['mag']=abs(h.gap)
    h['relative']=h.gap/h.zg0
    ray=pol.ray(h,h.u1,CAM,DIST)
    h['tau']=np.linalg.norm(ray,axis=1)
    return h,ray
def projections(oof):
    ray=pol.ray(oof,oof.u1,CAM,DIST)
    target=oof[['ref_x','ref_y','ref_z']].values
    q0=ray*oof.zg0.to_numpy()[:,None]
    step=ray*oof.gap.to_numpy()[:,None]
    a=((target-q0)*step).sum(1)
    b=(step**2).sum(1)
    active=b>1.e-12
    alpha=np.clip(a[active]/b[active],0.,1.)
    t=oof[active]
    # A tie carries no information about which endpoint to choose.
    wt=b[active]*pol.weigh(t)
    return ExtraTreesRegressor(n_estimators=256,min_samples_leaf=10,random_state=301226,max_features=1.,n_jobs=1).fit(t[G+COLS+AUX],alpha,sample_weight=wt)
def fit(t):
    folds=t.groupby('air')['seq'].transform(lambda s:s.map({a:i%4 for i,a in enumerate(sorted(set(s)))}))
    rows=[]
    for j in range(4):
        tr,va=t[folds!=j],t[folds==j]
        assert not set(map(tuple,tr[F].values))&set(map(tuple,va[F].values))
        rows.append(components(va,fit_base(tr))[0])
    h=pd.concat(rows).sort_index()
    assert h.index.equals(t.index)
    return fit_base(t),projections(h),train(t,MAP)
def predict(x,models):
    base,blend,mapper=models
    u,r=components(x,base)
    a=blend.predict(u[G+COLS+AUX])
    assert (a>=0).all() and (a<=1+1.e-12).all()
    z=np.column_stack([u.zg0,mapper.predict(u[MAP]),u.zj,(u.zg0+u.zj)/2,u.zg0+u.gap*a])
    return u.u1.to_numpy(),r,z,a
def analyze(t,x,baseline):
    models=fit(t)
    cols=list(dict.fromkeys(G+COLS+['air','u','v']))
    u,r,z,a=predict(x[cols],models)
    truth=x[['ref_x','ref_y','ref_z']].to_numpy()
    d=x[ID+['fraction','keep','uniform','cross','complete']].copy()
    for idx,k in enumerate(PRED[:-1]):
        d[k]=100*np.linalg.norm(r*z[:,idx,None]-truth,axis=1)
    d['separate']=baseline.gate
    np.testing.assert_allclose(d['shape'],baseline.always,atol=1.e-8)
    d['native']=100*np.linalg.norm(r*x.q50.to_numpy()[:,None]-truth,axis=1)
    d['weight']=a
    d['projected']=100*np.linalg.norm(r*np.clip((truth*r).sum(axis=1)/(r*r).sum(axis=1),
          np.minimum(z[:,0],z[:,2]),np.maximum(z[:,0],z[:,2]))[:,None]-truth,axis=1)
    assert (d.projected<=d.fusion+1.e-8).all()
    return d,models
def panels(x):
    full=x[x.complete==1]
    yield 'balanced',full
    for i in [1,.75,.5,.25]:
        part=full[full.fraction==i]
        if len(part):yield str(int(i*100)),part
    u=x[(x.fraction==1)&(x.uniform==1)]
    if len(x)>400:yield 'systematic',u
    yield 'crossing',x[x.cross==1]
def table(d,name,scope):
    res=[];stances=[]
    native=['native'] if name in {'da2','dp2','jeveration','da3m'} else []
    for tag,g in panels(d):
        if not len(g):continue
        fields=PRED+native+['weight','projected']
        v=g.groupby(ID+['fraction'])[fields].mean().groupby(ID).mean()
        flights=v.groupby(F).mean()
        assert len(flights)==41
        if tag=='balanced':
            tmp=flights.reset_index()
            tmp['flight_group']=tmp.air+'_'+tmp.seq.str.replace('/','_',regex=False)
            stances.append(tmp.drop(columns='seq').assign(model=name,sample=scope))
        for method in PRED+native:
            if method=='fusion':continue
            for pair in ([('fusion','shape'),('joint','shape'),('map','shape')] if method=='shape' else [('fusion',method)]):
                a,b=pair
                loss=flights[a]-flights[b]
                res.append(dict(sample=scope,model=name,panel=tag,views=len(g),images=len(v),flights=len(flights),**flights.mean().to_dict(),
                                delta=a+'-'+b,**contrast(loss.to_numpy())))
    return pd.DataFrame(res),pd.concat(stances)
def source(name,scope):
    lengths={'core':650,'full':8011}
    df=ordered().iloc[:lengths[scope]].copy()
    z=pd.read_csv(ROOT/'descriptors'/(name+'.csv.gz')).iloc[:len(df)]
    assert len(z)==len(df) and np.isfinite(z.values).all()
    a=pol.annotate(pd.concat([df,z],axis=1)).sort_values('measure_row').reset_index(drop=True)
    return a[(a.role=='fit')&(a.complete==1)],a[a.role=='test']
def run(names,scope):
    out=ROOT/'results';out.mkdir(exist_ok=True)
    first=True
    res=[];ft=[]
    for name in names:
        t,x=source(name,scope)
        assert len(t.groupby(F))==46 and len(x.groupby(F))==41
        assert set(map(tuple,t[F].values)).isdisjoint(set(map(tuple,x[F].values)))
        if first:
            baseline=pol.metrics(x,pol.fit(t),CAM,DIST)
            first=False
        d,_=analyze(t,x,baseline)
        r,f=table(d,name,scope)
        print(name,r[(r.delta=='fusion-shape')&r.panel.isin(['balanced','crossing','systematic'])][['panel']+PRED+['diff','lo','hi']].round(3).to_string(index=False),flush=True)
        res.append(r);ft.append(f)
        pd.concat(res).to_csv(out/(scope+'.csv'),index=False,float_format='%.10f')
        pd.concat(ft).to_csv(out/(scope+'_flights.csv'),index=False,float_format='%.10f')
if __name__=='__main__':
    with threadpool_limits(limits=1):
        run(sys.argv[2:],sys.argv[1])

