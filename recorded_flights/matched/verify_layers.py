"""CPU check of the fitted CTU output convolutions on cached adaptation cells.

Run after features.py (more, later) and train.py with the two official checkpoints.
No checkpoint is modified on disk. The grid cell is recovered from the original
decoded corners, independently rounded and checked against all sixteen coordinates.
All coordinate discrepancies use pixels on the 640 by 640 network input unless
the column specifies sensor pixels. CV MSE uses original sensor pixels squared.
"""
from pathlib import Path
from collections import Counter
import sys
import numpy as np
import pandas as pd
from scipy.linalg import solve
import torch
from torch.nn.functional import conv2d
from threadpoolctl import threadpool_limits

import train as t
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'ends/pnp'))
import network


def heads(air):
    model=network.read(air)
    pose=list(model._modules['model']._modules.values())[-1]
    assert pose.stride.tolist()==[8,16,32] and pose.na==3 and pose.no==20
    out=[]
    for layer in pose._modules['m']._modules.values():
        if type(layer).__name__=='Sequential':
            layer=list(layer._modules.values())[-1]
        assert layer.kernel_size==layer.stride==(1,1) and layer.groups==1
        w,b=(layer._parameters[key].detach().float().clone() for key in ['weight','bias'])
        assert w.shape[0]==len(b)==60
        out.append((w,b))
    assert len(out)==3
    return out


def solutions(H,Y,w,grid,primal=False):
    # Independent positive-definite solves, including the penalized intercept.
    # Use smaller covariance matrices for CV, always primal for final weights.
    A=H*np.sqrt(w[:,None])
    B=Y*np.sqrt(w[:,None])
    direct=primal or H.shape[0]>=H.shape[1]
    gram=A.T@A if direct else A@A.T
    rhs=A.T@B if direct else B
    scale=np.trace(gram)
    for lam in grid:
        normal=gram.copy()
        normal.flat[::len(gram)+1]+=lam*scale
        beta=solve(normal,rhs,assume_a='pos',check_finite=False)
        yield beta if direct else A.T@beta


def verify_ridge(g,x,uv,target,params,report):
    seq=g.seq.to_numpy()
    counts=Counter(seq)
    folds={s:i%4 for i,s in enumerate(sorted(counts))}
    assert len(counts)==report.flights.iloc[0] and len(g)==report.usable.iloc[0]
    alphas=report.lambda_.to_numpy()
    best=report[report.selected==1].lambda_.item()
    error=np.zeros(len(alphas))
    differences=[]
    for (j,k),subset in g.groupby(['scale','anchor']):
        h=x[subset.index,:int(subset.nfeat.iloc[0])].astype(float)
        h=np.c_[h,np.ones(len(h))]
        y=target[subset.index]-uv[subset.index]
        w=np.array([1/counts[s] for s in subset.seq])
        fold=np.array([folds[s] for s in subset.seq])
        stride=[8,16,32][j]
        ref=next(solutions(h,y,w,[best],primal=True))/(2*stride)
        stored=params[f's{j}_a{k}']
        differences.append(abs(ref-stored).max())
        np.testing.assert_allclose(ref,stored,rtol=1e-6,atol=1e-8)
        for f in np.unique(fold):
            idx=fold==f
            if idx.all():
                error+=np.sum(w[:,None]*y**2)
                continue
            for m,b in enumerate(solutions(h[~idx],y[~idx],w[~idx],alphas)):
                error[m]+=np.sum(w[idx,None]*(y[idx]-h[idx]@b)**2)
    assert len(differences)==len(params)
    cv=error*9/(len(counts)*16)
    assert alphas[np.argmin(cv)]==best
    np.testing.assert_allclose(cv,report.cv_mse_px2,rtol=1e-8,atol=1e-7)
    return max(differences),abs(cv-report.cv_mse_px2.to_numpy()).max()


def replay(df,x,uv,base,params):
    pred=t.update(df,x,uv,params)
    misses=df.scale<0
    np.testing.assert_equal(pred[misses],uv[misses])
    metrics=Counter()
    before=0
    for j,(w,b) in enumerate(base):
        rows=df[df.scale==j]
        if rows.empty:
            continue
        stride=[8,16,32][j]
        assert (rows.nfeat==w.shape[1]).all()
        features=torch.from_numpy(x[rows.index,:w.shape[1]])[:,:,None,None]
        # Install the weight and bias deltas into copies of the official 1x1 kernels.
        dw=torch.zeros_like(w)
        db=torch.zeros_like(b)
        for a in range(3):
            key=f's{j}_a{a}'
            if key not in params:
                continue
            sl=slice(20*a+2,20*a+18)
            delta=torch.from_numpy(params[key])
            dw[sl,:,0,0]=delta[:-1].T
            db[sl]=delta[-1]
        fixed=torch.arange(60)%20
        fixed=(fixed<2)|(fixed>=18)
        assert torch.equal((w+dw)[fixed],w[fixed]) and torch.equal((b+db)[fixed],b[fixed])
        def forward(feat,kernel,bias):
            return conv2d(feat,kernel,bias).reshape(len(rows),3,20)
        old=forward(features,w,b)
        new=forward(features,w+dw,b+db)
        assert torch.equal(old[:,:,[0,1,18,19]],new[:,:,[0,1,18,19]])
        score=lambda y:y[:,:,18:].sigmoid().prod(dim=2)
        assert torch.equal(score(old),score(new))
        ids=(torch.arange(len(rows)),torch.tensor(rows.anchor.to_numpy().copy(),dtype=torch.long))
        conf=score(old)[ids].numpy()
        cache_conf=np.max(abs(conf-rows.confidence.to_numpy()))
        assert cache_conf<.0001,cache_conf
        # Recover the shared integer (column,row) from the frozen feature responses.
        p=uv[rows.index]
        cell=(p/stride+.5-2*old[ids][:,2:18].numpy()).reshape(-1,8,2)
        xy=np.rint(cell.mean(axis=1))
        assert ((xy>=0)&(xy<640//stride)).all()
        grid=np.tile(xy,8)
        decode=lambda y:(2*y[ids][:,2:18].numpy()+grid-.5)*stride
        original=np.max(abs(decode(old)-p))
        updated=np.max(abs(decode(new)-pred[rows.index]))
        assert max(original,updated)<.1,(original,updated)
        # Double precision isolates the update identity from GPU/CPU rounding.
        f64=features.double()
        p64=decode(forward(f64,w.double(),b.double()))
        q64=decode(forward(f64,w.double()+dw.double(),b.double()+db.double()))
        algebraic=np.max(abs(q64-p64-(pred[rows.index]-p)))
        assert algebraic<1e-8,algebraic
        for col,value in dict(max_base_px=original,max_updated_px=updated,
                              max_change64_px=algebraic,max_conf_cache=cache_conf).items():
            metrics[col]=max(metrics[col],value)
        before+=len(rows)
    assert before==sum(~misses)
    return dict(cached_cells=before,missing=int(misses.sum()),unchanged_noncorner=True,
                max_conf_change=0.,**metrics)


@torch.inference_mode()
def run():
    scores=pd.read_csv(t.O/'penalties.csv',dtype={'fit':str})
    output=[]
    for air in ['mavic2','phantom4']:
        base=heads(air)
        df,x,uv,target=t.read(air,['more','later'])
        assert (df.air==air).all()
        for fit in ['all','01','02','03','intact']:
            report=scores[(scores.air==air)&(scores.fit==fit)]
            g=df[(df.fraction==1)] if fit=='intact' else df[~df.seq.str.startswith(fit+'/')]
            assert len(g)==report.n.iloc[0]
            with np.load(t.INT/f'{air}_weights_{fit}.npz',allow_pickle=False) as archive:
                params=dict(archive)
            weight,cv=verify_ridge(g[g.scale>=0],x,uv,target,params,report)
            result=dict(air=air,fit=fit,heads=len(params),max_coefficient=weight,
                        max_cv_mse_sensor_px2=cv,**replay(df,x,uv,base,params))
            output.append(result)
            print(air,fit,result['max_updated_px'],weight,cv,flush=True)
    pd.DataFrame(output).to_csv(t.O/'layer_audit.csv',index=False)


if __name__=='__main__':
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        run()

