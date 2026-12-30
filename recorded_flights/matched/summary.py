"""Recompute comparisons from per-view errors without learned weights or images."""
from train import O,F,ID,K
import pandas as pd,numpy as np
def contrast(d):
    y=d.values
    bs=np.random.default_rng(301226).integers(0,len(y),(20000,len(y)))
    lo,hi=np.percentile(y[bs].mean(1),[2.5,97.5])
    return dict(diff=y.mean(),lo=lo,hi=hi,positive=sum(y>0),min_loo=(y.sum()-max(y))/(len(y)-1),max_loo=(y.sum()-min(y))/(len(y)-1))
def complete(g,names):
    s=g[g[names].notna().all(axis=1)].groupby(ID)
    images=s[names].mean()[s.size()==(1 if g.fraction.iloc[0]==1 else 2)]
    return len(images),images.groupby(F).mean()
def make():
    d=pd.read_csv(O/'measurements.csv.gz',dtype={'fold':str})
    assert len(d)==5656 and not d.duplicated(['group','fit']+K).any()
    for key in ('raw','trained','sil'):
        squared=d[key]**2-d[key+'_floor']**2
        assert squared.min()>-1e-7
        d[key+'_along']=np.sqrt(squared.clip(lower=0))
    main=[];effects=[];flights=[]
    for (sample,mode,f),g in d.groupby(['group','fit','fraction'],sort=False):
        info=dict(panel=sample,fit=mode,width=f)
        names=['sil','trained','trained_cap','subset']
        n,a=complete(g,names)
        valid=dict(attempts=len(g),miss=sum(g.scale<0),flights=len(a),pairs=n)
        for key in ['raw','trained','sil','trained_cap','raw_cap']:
            valid[key+'_valid']=g[key].count()
            valid[key+'_44']=sum(g[key]<=44)
            if key in ['trained','raw']:valid[key+'_behind']=sum(g[key+'_z']<=0)
        main.append(dict(**info,**valid,**a.mean().to_dict(),**contrast(a.trained-a.sil)))
        flights.append(a.reset_index().assign(**info))
        for kind,h,fields,x,y in [
            ('common',g,names+['raw','raw_cap','sil_floor','trained_floor','raw_floor','raw_along','trained_along','sil_along'],'raw','trained'),
            ('clipped',g,names+['raw','raw_cap'],'trained_cap','sil'),
            ('subset',g,names,'trained','subset'),
            ('clock',g[~((g.seq=='03/0311')&(g.idx==468)&(g.air=='phantom4'))],names,'trained','sil'),
            ('mavic2',g[g.air=='mavic2'],names,'trained','sil'),
            ('phantom4',g[g.air=='phantom4'],names,'trained','sil'),
            ('intact',g,names+['intact','raw'],'intact','trained')]:
            if kind=='intact' and mode=='omit':continue
            count,b=complete(h,fields)
            effects.append(dict(**info,test=kind,pairs=count,flights=len(b),**b.mean().to_dict(),delta=x+'-'+y,**contrast(b[x]-b[y])))
    pd.concat(flights).to_csv(O/'flights.csv',index=False)
    pd.DataFrame(main).to_csv(O/'summary.csv',index=False)
    pd.DataFrame(effects).to_csv(O/'sensitivity.csv',index=False)
    ext=pd.read_csv(O/'angles.csv.gz',dtype={'seq':str})
    assert len(ext)==1386 and not ext.duplicated(K).any()
    tables=[]
    for (air,f),g in ext.groupby(['air','fraction']):
        for cam,h in [('all',g),*g.groupby('seq')]:
            cols=['raw','trained','sil']
            rec=dict(air=air,width=f,camera=cam,attempts=len(h),miss=sum(h.scale<0))
            for k in cols:
                rec[k+'_n']=h[k].count()
                rec[k+'_deg']=h[k].mean()
                if k!='sil':rec[k+'_behind']=sum(h[k+'_z']<=0)
            j=h.dropna(subset=cols).groupby(['seq','idx'])
            paired=j[cols].mean()[j.size()==(1 if f==1 else 2)]
            tables.append(dict(**rec,paired=len(paired),**paired.mean().to_dict()))
    pd.DataFrame(tables).to_csv(O/'transfer.csv',index=False)
    print(pd.DataFrame(main).round(2).to_string(index=False))
if __name__=='__main__':make()

