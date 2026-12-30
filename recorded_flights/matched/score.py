"""Cross-fitted 3-D comparison. Never use an evaluation pose for model fitting."""
from train import D,O,INT,ID,F,K,read,GROUPS,AIRS
from geometry import R,centers,directions,adapt
import learn
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
cols=learn.BOX+learn.AREA+learn.ENDS
def tree(g):
    return learn.ExtraTreesRegressor(**learn.CFG).fit(g[cols],g.ref_z,sample_weight=1/g.groupby(F).h.transform('size').values)
def trainset():
    tr=pd.concat([learn.read(k) for k in GROUPS],ignore_index=True)
    observed=pd.concat([read(a,GROUPS)[0] for a in AIRS],ignore_index=True)
    tr=tr.merge(observed[K+['scale']],on=K,validate='one_to_one',sort=False)
    assert len(tr)==4487 and tr.groupby(F).ngroups==46
    assert not tr.duplicated(K).any()
    return tr
def fit(tr,omission):
    if omission=='all':
        low=pd.read_csv(R/'outputs/fit.csv').groupby('air').aspect.quantile(.25)
        bounds=pd.read_csv(R/'height/scores/calibration.csv',index_col=0).values[:,[0,2]]
        bounds=dict(zip(AIRS,bounds))
    else:
        tr=tr[tr.seq.str[:2]!=omission]
        intact=tr[tr.fraction==1].copy()
        low=(intact.w/intact.h).groupby(intact.air).quantile(.25)
        bounds={a:np.percentile(d.ref_z,[5,95]) for a,d in intact.groupby('air')}
    print('fit',omission,len(tr),low.to_dict(),bounds,flush=True)
    return tree(tr),tree(tr[tr.scale>=0]),low,bounds
def floor(pred,ref):
    u=pred/np.linalg.norm(pred,axis=1)[:,None]
    return error(u*np.maximum(0,(u*ref).sum(1))[:,None],ref)
def error(pred,ref):
    return 100*np.linalg.norm(pred-ref,axis=1)
def score(air,key,mode,models,tr):
    df,x,p,_=read(air,[key])
    if key=='first':m=learn.read('first')
    else:
        m=pd.read_csv(D/'session.csv.gz')
        m['cx']=(m.u-976.8189)/1979.4
        m['cy']=(m.v-533.9717)/1979.1
        m['mavic']=(m.air=='mavic2').astype(int)
    g=df.merge(m[K+cols+['u','v','returned']],on=K,validate='one_to_one',sort=False)
    assert df[K].equals(g[K]) and g.returned.all()
    assert not set(zip(g.air,g.seq)).intersection(zip(tr.air,tr.seq))
    g['fold']=g.seq.str[:2] if mode=='omit' else 'all'
    g['fit']=mode
    out=[]
    for fold,s in g.groupby('fold'):
        s=s.copy()
        reg,paired,low,bounds=models[fold]
        ref=s[['ref_x','ref_y','ref_z']].values
        r=directions(s,low[air])
        s['sil_floor']=floor(r,ref)
        for label,tree_ in [('sil',reg),('subset',paired)]:
            pred=tree_.predict(s[cols])
            s[label]=error(r*pred[:,None],ref)
        pred={'raw':p,'trained':adapt(air,fold,s,x,p)}
        if fold=='all':pred['intact']=adapt(air,'intact',s,x,p)
        for name,uv in pred.items():
            c=centers(air,uv[s.index])
            s[name+'_z']=c[:,2]
            c[c[:,2]<=0]=np.nan
            s[name]=error(c,ref)
            s[name+'_floor']=floor(c,ref)
            c*=np.clip(c[:,2],*bounds[air])[:,None]/c[:,2,None]
            s[name+'_cap']=error(c,ref)
        out.append(s)
    return pd.concat(out).sort_index()
def run():
    tr=trainset()
    models={fold:fit(tr,fold) for fold in ['all','01','02','03']}
    a=pd.concat([score(air,k,mode,models,tr) for air in AIRS for k in ['first','session'] for mode in ['all','omit']],ignore_index=True)
    old=a[(a.group=='first')&(a.fit=='all')]
    prev=pd.read_csv(R/'ends/pnp/observed.csv')
    b=old.merge(prev,on=K+['lo','hi'],validate='one_to_one')
    assert len(b)==len(old)==1708 and ((b.scale<0)==(b.status=='miss')).all()
    print('pnp absolute cm deviation',abs(b.raw-b.cm).describe())
    np.testing.assert_allclose(b.raw,b.cm.where(b.z_m>0),atol=.0001,equal_nan=True)
    baseline=pd.read_csv(R/'ends/scores/predictions.csv.gz')
    b=old.merge(baseline[baseline['sample']=='first'][K+['ends']],on=K,validate='one_to_one')
    print('silhouette absolute cm deviation',abs(b.sil-b.ends).describe())
    assert len(b)==1708
    np.testing.assert_allclose(b.sil,b.ends,atol=.0001)
    keep=['group','fit','fold']+K+['scale','sil','subset','sil_floor','trained_floor','raw_floor']+[prefix+s for prefix in ['raw','trained','intact'] for s in ['','_cap','_z']]
    a[keep].to_csv(O/'measurements.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(a.groupby(['group','fit','fraction'])[['sil','raw','trained']].mean())
if __name__=='__main__':
    with threadpool_limits(limits=2):run()

