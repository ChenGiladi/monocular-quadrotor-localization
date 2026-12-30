"""Learn the 16 linear corner outputs in each final 1x1 convolution, leaving object selection fixed.
The returned tensors are genuine weight and bias deltas (feature dimension last after transposition).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import json,sys
from threadpoolctl import threadpool_limits
from scipy.linalg import eigh
D=Path(__file__).resolve().parent
INT=D/'internal'
O=D/'results'
O.mkdir(exist_ok=True)
ID=['air','seq','idx']
K=ID+['fraction','keep']
F=ID[:2]
REG=np.array([1.e-5,1.e-4,1.e-3,1.e-2,.1])
AIRS=['mavic2','phantom4']
GROUPS=['more','later']
def read(air,groups):
    sets=[];vec=[];xy=[];lab=[]
    for group in groups:
        if group=='later' and air=='phantom4':continue
        name=INT/(air+'_'+group)
        z=pd.read_csv(name.with_suffix('.csv'),dtype={'seq':str})
        with np.load(name.with_suffix('.npz'),allow_pickle=False) as f:
            sets.append(z)
            vec.append(f['x']);xy.append(f['uv'].astype('d'));lab.append(f['target'])
    df=pd.concat(sets,ignore_index=True)
    assert not df.duplicated(K).any()
    pad=max(x.shape[1] for x in vec)
    X=np.vstack([np.pad(x,((0,0),(0,pad-x.shape[1]))) for x in vec])
    pred=np.vstack(xy)
    target=np.vstack(lab)/3+np.tile([0,140],8)
    assert len(X)==len(df)==len(pred)==len(target)
    return df,X,pred,target
def name(j,k):return 's%d_a%d'%(j,k)
def design(x,g):
    n=g.nfeat.iloc[0]
    assert (g.nfeat==n).all()
    return np.column_stack([x[g.index,:n].astype('d'),np.ones(len(g))])
def solution(x,y,w,regs):
    sw=np.sqrt(w)[:,None]
    a=x*sw;b=y*sw
    norm=np.square(a).sum()
    # Use the smaller of the primal and dual symmetric systems.
    dual=len(x)<x.shape[1]
    v,U=eigh(a@a.T if dual else a.T@a,check_finite=False)
    lhs=a.T@U if dual else U
    rhs=U.T@(b if dual else a.T@b)
    for lam in regs:
        yield lhs@(rhs/(np.maximum(0,v[:,None])+lam*norm))
def optimize(g,x,p,target):
    good=g[g.scale>=0].copy()
    assert len(good)>0
    good['weight']=1/good.groupby(F)['idx'].transform('size')
    ids={seq:k%4 for k,seq in enumerate(sorted(good.seq.unique()))}
    fold=good.seq.map(ids)
    errors=np.zeros(len(REG))
    delta=target-p
    for (j,k),a in good.groupby(['scale','anchor']):
        H=design(x,a)
        b=delta[a.index]
        w=a.weight.values
        for n in range(4):
            test=(fold.loc[a.index].to_numpy()==n)
            if not test.any():continue
            if test.all():
                errors+=np.sum(b*b*w[:,None])
                continue
            for i,B in enumerate(solution(H[~test],b[~test],w[~test],REG)):
                errors[i]+=np.sum(np.square(H[test]@B-b[test])*w[test,None])
    # PnP uses the 8 corners, not the center point, confidence or class.
    best=REG[errors.argmin()]
    records=[];params={}
    for (j,k),a in good.groupby(['scale','anchor']):
        H=design(x,a)
        stride=8<<j
        B=next(solution(H,delta[a.index],a.weight.values,[best]))
        params[name(j,k)]=(B/(2*stride)).astype('f')
        records.append(dict(scale=j,anchor=k,n=len(a),features=H.shape[1]-1,update_norm=np.linalg.norm(B/(2*stride))))
    return params,best,errors/(good.weight.sum()*16)*9,records
def update(df,x,p,params):
    out=p.copy()
    for (j,k),a in df[df.scale>=0].groupby(['scale','anchor']):
        tag=name(j,k)
        if tag in params:
            out[a.index]+=2*(8<<j)*design(x,a)@params[tag]
    return out
def fit():
    report=[];counts=[]
    for air in AIRS:
        df,x,p,target=read(air,GROUPS)
        for ex in ['all','01','02','03','intact']:
            g=df if ex=='all' else df[df.fraction==1] if ex=='intact' else df[df.seq.str[:2]!=ex]
            if ex in ('01','02','03'):assert ex not in set(g.seq.str[:2])
            params,alpha,mse,clusters=optimize(g,x,p,target)
            np.savez(INT/(air+'_weights_'+ex+'.npz'),**params)
            for c in clusters:counts.append(dict(air=air,fit=ex,**c))
            for lam,score in zip(REG,mse):
                report.append(dict(air=air,fit=ex,flights=g.seq.nunique(),n=len(g),usable=(g.scale>=0).sum(),lambda_=lam,
                                   selected=int(lam==alpha),cv_mse_px2=score))
            print(air,ex,len(g),sum(g.scale>=0),alpha,'MSE',mse.round(2),flush=True)
    pd.DataFrame(report).to_csv(O/'penalties.csv',index=False)
    pd.DataFrame(counts).to_csv(O/'layers.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):fit()

