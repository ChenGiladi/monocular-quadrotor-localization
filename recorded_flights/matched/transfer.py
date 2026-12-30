"""External bearing test on a supplied target window in a two-aircraft sequence."""
from train import D,INT,AIRS,K,O,read
from geometry import R,adapt,directions,centers
import cv2,numpy as np,pandas as pd
EXT=D/'external'
def cache(air,g,device):
    import torch
    from features import make_model,tensorize,save
    path=INT/(air+'_external.npz')
    if path.exists():return
    net=make_model(air,device)
    X=[];P=[];records=[]
    def images():
        for (cam,i),d in g.groupby(['seq','idx'],sort=False):
            im=cv2.imread(str(EXT/'internal/frames'/f'{cam}_{i}.png'))
            assert im.shape==(1082,1924,3)
            for r in d.itertuples():
                yield r,tensorize(im,r.lo,r.hi,region=(r.x0,r.y0,r.x1,r.y1))
    from itertools import islice
    it=images()
    with torch.inference_mode():
        while pack:=list(islice(it,4)):
            x=torch.from_numpy(np.stack([q[1] for q in pack])).to(device).permute(0,3,1,2).contiguous().float()/255
            for (r,_),(j,k,c,p,v) in zip(pack,net(x)):
                X.append(v.copy());P.append(p.copy())
                records.append(dict(air=air,seq=r.seq,idx=r.idx,fraction=r.fraction,keep=r.keep,
                                scale=j,anchor=k,confidence=c,nfeat=len(v)))
    assert len(records)==len(g)
    save(path,X,P,[np.full(16,np.nan)]*len(X),records)
    del net
    torch.cuda.empty_cache()
def angle(a,b):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),(a*b).sum(axis=1)))
def evaluate(g,air):
    df,x,p,_=read(air,['external'])
    g=g.copy()
    g['air']=air
    g=df.merge(g,on=K,validate='one_to_one',sort=False)
    assert len(df)==len(g)
    alpha=pd.read_csv(R/'outputs/fit.csv').groupby('air').aspect.quantile(.25)[air]
    trained=adapt(air,'all',df,x,p)
    for cam,s in g.groupby('seq'):
        r=s.iloc[0]
        A=np.array([[r.fx,0,r.cx],[0,r.fy,r.cy],[0,0,1]])
        dist=np.array([r['d'+str(j)] for j in range(5)],float)
        ref=s[['ref_x','ref_y','ref_z']].values
        g.loc[s.index,'sil']=np.where(s.returned,angle(directions(s,alpha,A,dist),ref),np.nan)
        for name,uv in [('raw',p),('trained',trained)]:
            c=centers(air,uv[s.index],A,dist,1924,1082)
            g.loc[s.index,name+'_z']=c[:,2]
            g.loc[s.index,name]=np.where(c[:,2]>0,angle(c,ref),np.nan)
    return g[K+['target','scale','raw_z','trained_z','raw','trained','sil']]
if __name__=='__main__':
    import torch
    g=pd.read_csv(EXT/'manifest.csv',dtype={'seq':str})
    assert len(g)==693
    results=[]
    for air in AIRS:
        cache(air,g,'cuda' if torch.cuda.is_available() else 'cpu')
        results.append(evaluate(g,air))
    out=pd.concat(results,ignore_index=True)
    out.to_csv(O/'angles.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    print(out.groupby(['air','fraction'])[['raw','trained','sil']].agg(['count','mean']))

