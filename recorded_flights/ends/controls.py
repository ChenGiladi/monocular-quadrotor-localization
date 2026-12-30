"""Exploratory contrasts. Does a change in direction replicate, and what does crop training add?"""
from learn import HERE,ROOT,OUT,TRIAL,FLT,ID,KEY,CFG,AREA,BOX,ENDS,read
from sklearn.ensemble import ExtraTreesRegressor
import numpy as np
import pandas as pd
def paired(v,seed=31207):
    a=np.asarray(v)
    b=np.random.default_rng(seed).integers(len(a),size=(20000,len(a)))
    lo,hi=np.percentile(a[b].mean(axis=1),[2.5,97.5])
    return dict(gain=a.mean(),lo=lo,hi=hi,wins=int((a>1e-9).sum()),flights=len(a))

def main():
    rows=[]
    for sample,seed in zip(['first','more','later','unused'],[117,1414,27183,31207]):
        src=pd.read_csv(ROOT/TRIAL[sample])
        g=src.merge(src[src.fraction<1][ID].drop_duplicates(),on=ID,validate='many_to_one')
        col='edge' if sample=='first' else 'low'
        assert g.returned.all()
        for f,a in g.groupby('fraction'):
            df=a.groupby(ID)[['mid',col]].mean().groupby(FLT).mean()
            rows.append(dict(sample=sample,fraction=f,frames=a.groupby(ID).ngroups,mid=df.mid.mean(),
                             corrected=df[col].mean(),**paired(df.mid-df[col],seed)))
    out=pd.DataFrame(rows)
    out.to_csv(OUT/'direction.csv',index=False)
    print(out.round(3).to_string(index=False))
    a=pd.read_csv(OUT/'flights.csv')
    y=[]
    for (panel,f),g in a.groupby(['panel','fraction']):
        y.append(dict(panel=panel,fraction=f,**paired(g.box-g['global'])))
    t=pd.DataFrame(y)
    t.to_csv(OUT/'added_area.csv',index=False)
    print(t[t.panel=='unused'].round(4).to_string(index=False))
    learn=pd.concat([read(k) for k in ['more','later']])
    learn=learn[learn.fraction==1]
    assert len(learn)==641
    cols=BOX+AREA+ENDS
    fit=ExtraTreesRegressor(**CFG).fit(learn[cols],learn.ref_z,sample_weight=1/learn.groupby(FLT).h.transform('size').values)
    full=pd.read_csv(OUT/'predictions.csv.gz')
    new=[]
    for k in ['unused','first']:
        a=read(k)
        a['intact_z']=fit.predict(a[cols])
        a=a[KEY+['intact_z']].merge(full[full['sample']==k],on=KEY,validate='one_to_one')
        a['intact']=100*np.hypot(a.floor,a.rnorm*(a.intact_z-a.best))
        if k=='first':
            q=pd.read_csv(HERE/'pnp/observed.csv')
            a=a.merge(q[KEY+['z_m','status','cm']],on=KEY,validate='one_to_one')
            a=a[(a.status=='ok')&(a.z_m>0)]
            a=a[(a.fraction==1)|(a.groupby(ID+['fraction']).cm.transform('size')==2)]
        for f,t in a.groupby('fraction'):
            g=t.groupby(ID)[['intact','ends']].mean().groupby(FLT).mean()
            new.append(dict(panel=k,fraction=f,images=t.groupby(ID).ngroups,**g.mean().to_dict(),**paired(g.intact-g.ends)))
    t=pd.DataFrame(new)
    t.to_csv(OUT/'training.csv',index=False)
    print(t.round(3).to_string(index=False))
if __name__=='__main__':main()

