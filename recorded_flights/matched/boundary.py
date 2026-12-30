"""Additional natural crossings, reference sensitivity and factorial comparisons."""
from train import O,D,INT,read,F,K,ID,AIRS
from geometry import R,t,adapt,centers,directions
from score import fit,trainset,cols,error,floor
from summary import contrast,complete
from extract import runone
import numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
from concurrent.futures import ThreadPoolExecutor
def targets(g,lookup,origin=False):
    def one(k):
        record=lookup[k.air,k.seq]
        p=np.array(record['pos'][k.idx])
        return t.A[:,:3]@p+t.A[:,3] if origin else t.optical(k.air,p,record['quat'][k.idx])
    return np.stack([one(k) for k in g.itertuples()])
def load_masks():
    src=pd.read_csv(R/'extended.csv').set_index(ID)
    rows=pd.read_csv(R/'outputs/trial.csv').query('cross==1 and fraction==1')
    assert len(rows)==236
    jobs=[]
    for r in rows.itertuples():
        ref=src.loc[r.air,r.seq,r.idx]
        jobs.append((r.air,r.seq,r.idx,'rgb',ref.file,ref.sha256,[r]))
    with ThreadPoolExecutor(max_workers=3) as pool:
        out=pd.DataFrame([p[0] for p in pool.map(runone,jobs)])
    fn=R/'rgb/visual_crossings.csv'
    if fn.exists():
        visual=pd.read_csv(fn)
        assert len(visual)==236 and (visual.visual=='yes').sum()==148
        out=out.merge(visual[ID+['visual']],on=ID,validate='one_to_one')
    else:out['visual']='unavailable'
    return out
def run():
    lookup=t.read_archive()
    masks=load_masks()
    tr=trainset()
    models={fold:fit(tr,fold) for fold in ['01','02','03']}
    data=[]
    for key in ['natural','session']:
        m=masks if key=='natural' else pd.read_csv(D/'session.csv.gz').assign(visual='na')
        m['cx']=(m.u-976.8189)/1979.4
        m['cy']=(m.v-533.9717)/1979.1
        m['mavic']=(m.air=='mavic2').astype(int)
        for air in AIRS:
            df,x,p,_=read(air,[key])
            g=df.merge(m[K+cols+['u','v','visual']],on=K,validate='one_to_one',sort=False)
            assert df[K].equals(g[K])
            if key=='session':g=g[g.fraction==.5]
            for fold,s in g.groupby(g.seq.str[:2]):
                s=s.copy()
                reg,_,low,bounds=models[fold]
                ref=targets(s,lookup,origin=(key=='session'))
                r=directions(s,low[air])
                pred=r*reg.predict(s[cols])[:,None]
                s['sil']=error(pred,ref)
                s['sil_floor']=floor(pred,ref)
                for name,uv in [('raw',p),('trained',adapt(air,fold,s,x,p))]:
                    c=centers(air,uv[s.index])
                    s[name+'_z']=c[:,2]
                    c[c[:,2]<=0]=np.nan
                    s[name]=error(c,ref)
                    s[name+'_floor']=floor(c,ref)
                    c*=np.clip(c[:,2],*bounds[air])[:,None]/c[:,2,None]
                    s[name+'_cap']=error(c,ref)
                data.append(s)
    keep=['group','visual']+K+['scale','sil','sil_floor']+[key+suffix for key in ['raw','trained'] for suffix in ['','_cap','_z','_floor']]
    pd.concat(data)[keep].to_csv(O/'boundary.csv.gz',index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    with threadpool_limits(limits=2):run()

