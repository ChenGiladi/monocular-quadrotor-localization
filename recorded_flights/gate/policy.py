"""Learn the action-specific reduction in error from held-out training flights."""
from pathlib import Path
import numpy as np,pandas as pd,cv2
from sklearn.ensemble import ExtraTreesRegressor
B=Path(__file__).resolve().parent
O=B/'results'
O.mkdir(exist_ok=True)
F=['air','seq']
ID=F+['idx']
K=ID+['fraction','keep']
ENDS=[f'{e}{n}_{s}' for e in ['up','dn'] for n in [5,20] for s in ['gap','far','mass','center','wall']]
SHAPE=['ratio','touch','area','mx','my','sx','sy']+ENDS
FULL=['w','h','side','cx','cy','mavic']+[k for k in SHAPE if k!='touch']
XY=SHAPE+['step']
Z=FULL+['z0','z1','change']
def annotate(g):
    g=g.copy()
    g['mavic']=(g.air=='mavic2').astype(int)
    g['cx']=(g.u-976.8189)/1979.4
    g['cy']=(g.v-533.9717)/1979.1
    return g
def weigh(g):
    return 1/g.groupby(F).idx.transform('size').to_numpy()
def tree(g,X,target,gate=False):
    model=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=10 if gate else 5,
            random_state=301226 if gate else 31207,max_features=1.,n_jobs=1)
    return model.fit(g[X],target,sample_weight=weigh(g))
def complete(g):
    return g[(g.groupby(ID).idx.transform('size')==7)&(g.groupby(ID).returned.transform('sum')==7)].copy()
def fit_pair(g):
    intact=g[g.fraction==1]
    alpha=(intact.w/intact.h).groupby(intact.air).quantile(.25)
    return tree(intact,FULL,intact.ref_z),tree(g,FULL,g.ref_z),alpha,float((intact.w/intact.h).quantile(.25))
def horizontal(g,alpha):
    g=g.copy()
    g['step']=np.maximum(0,alpha-g.w/g.h)*.5*(g.side!=0)
    g['u1']=g.u+g.side*g.step*g.h
    return g
def candidates(g,pair):
    m,n,alpha,_=pair
    t=horizontal(g,g.air.map(alpha))
    t['z0']=m.predict(t[FULL])
    t['z1']=n.predict(t[FULL])
    t['change']=t.z1-t.z0
    return t
def distance(g,u):
    return np.hypot(u-g.ref_u,g.v-g.ref_v)
def fit(g):
    train=complete(annotate(g[g.role=='fit']))
    assert train.groupby(F).ngroups==46
    refolds=pd.Series(index=train.index,dtype=float)
    for k,h in train.groupby('air'):
        refolds.loc[h.index]=h.seq.map({s:i%4 for i,s in enumerate(sorted(h.seq.unique()))})
    oof=[]
    for f in range(4):
        a=train[refolds!=f]
        b=train[refolds==f]
        assert set(map(tuple,a[F].values)).isdisjoint(map(tuple,b[F].values))
        oof.append(candidates(b,fit_pair(a)))
    t=pd.concat(oof).sort_index()
    active=t[t.step>0]
    y=(distance(active,active.u)-distance(active,active.u1))/active.h
    z=100*((t.z0-t.ref_z).abs()-(t.z1-t.ref_z).abs())
    a=tree(active,XY,y,True)
    b=tree(t,Z,z,True)
    models=fit_pair(train)
    print('fit',len(train),len(active),'lower quartiles',models[2].to_dict(),models[3])
    return models,a,b
def choose(g,dx):
    g=g.copy()
    g['gu']=dx.predict(g[XY])
    g['choose_u']=((g.step>0)&(g.gu>0)).astype(int)
    g['ug']=np.where(g.choose_u,g.u1,g.u)
    return g
def decide(g,models):
    pair,dx,dz=models
    c=choose(candidates(annotate(g),pair),dx)
    c['gz']=dz.predict(c[Z])
    c['choose_z']=(c.gz>0).astype(int)
    c['zg']=np.where(c.choose_z,c.z1,c.z0)
    return c
def ray(g,u,K,dist):
    x=np.column_stack([u,g.v]).astype('d').reshape(-1,1,2)
    return np.column_stack([cv2.undistortPoints(x,K,dist).reshape(-1,2),np.ones(len(g))])
def angle(a,b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(axis=1)))
def metrics(g,models,C,dist):
    c=decide(g,models)
    null=decide(g.drop(columns=['fraction','keep','cross','uniform','role','idx','seq','ref_x','ref_y','ref_z','ref_u','ref_v']),models)
    np.testing.assert_array_equal(c[['choose_u','choose_z','ug','zg']],null[['choose_u','choose_z','ug','zg']])
    p=c[['ref_x','ref_y','ref_z']].values
    a,b,m=[ray(c,u,C,dist) for u in (c.u,c.u1,c.ug)]
    rule=(c.side!=0)&(c.ratio<1.)
    for col,r,z in [('never',a,c.z0),('always',b,c.z1),('only_z',a,c.z1),('only_u',b,c.z0),('gate',m,c.zg),
                ('ratio_rule',np.where(rule.to_numpy()[:,None],b,a),np.where(rule,c.z1,c.z0))]:
        c[col]=100*np.linalg.norm(r*np.array(z)[:,None]-p,axis=1)
    c['oracle']=c[['never','always','only_z','only_u']].min(axis=1)
    c['u0_loss']=distance(c,c.u)/c.h
    c['u1_loss']=distance(c,c.u1)/c.h
    c['ug_loss']=distance(c,c.ug)/c.h
    for label,z in [('z0',c.z0),('z1',c.z1),('zg',c.zg)]:
        c[label+'_loss']=100*abs(z-c.ref_z)
    for k,r in [('mid',a),('edge',b),('selected',m)]:c[k+'_deg']=angle(r,p)
    assert (c.gate>=c.oracle-1e-8).all()
    return c

