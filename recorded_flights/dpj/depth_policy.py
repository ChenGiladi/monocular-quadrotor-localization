"""Axial-depth gate on DPJAIT. Run from dpj/ after pixel_check.py and posthoc.py.
Uses R02_D1 effective pixel height and camera-specific axial reference quantiles.
Evaluation on the same R03_D1 paired camera-frames as posthoc.py.
Each side gets a separate decision. Neither the full height nor cut fraction
enters the policy. The cached reference points are used only for scoring.
"""
import csv, json, hashlib
from pathlib import Path
import numpy as np
import pixel_check as px
from pixel_check import d

CACHE=Path("internal/policy")
LEVELS=(1.,.75,.50,.25)
def key(f,s):
    return f"v{int(f*100)}_{s}"

def features(cam_info,ref):
    cam,K,D,B,P=cam_info
    folder=d.SRC/"R03_D1"
    path=folder/(cam+".avi")
    # Invalidate the cache if any source affecting the extracted pixels changes.
    digest=hashlib.sha256()
    for file in (Path(__file__),Path(px.__file__),Path(d.__file__)):
        digest.update(file.read_bytes())
    for file in (folder/"R03_D1.c3d",folder/"cameras_calibration.csv",folder/"dl_data"/(cam+".csv"),path):
        digest.update(ref["sha256"][file.relative_to(d.SRC).as_posix()].encode())
    digest.update(px.cv2.__version__.encode())
    digest.update(np.__version__.encode())
    filename=CACHE/(cam+"_"+digest.hexdigest()[:16]+".npz")
    if filename.exists():
        d.inp(path)
        with np.load(filename,allow_pickle=False) as z:
            res={(f,s):z[key(f,s)] for f,s in px.FRAC}
    else:
        _,_,_,_,res=px.video("R03_D1",cam_info)
        CACHE.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(filename,**{key(f,s):v for (f,s),v in res.items()})
    for mat in res.values():
        assert np.isfinite(mat).all() and np.all(np.diff(mat[:,0])>0)
        ids=np.searchsorted(B[:,0],mat[:,0])
        np.testing.assert_array_equal(B[ids,0],mat[:,0])
        np.testing.assert_allclose(P[ids],mat[:,5:],rtol=0,atol=1e-12)
    return res

def depth_policy(z,quantiles):
    q05,q50,q95=quantiles
    flag=z>q95
    return np.where(flag,q50,np.maximum(z,q05)),flag

def load():
    ref=json.loads((d.OUT/"pixel_audit.json").read_text())
    train,_=d.extract("R02_D1")
    test,_=d.extract("R03_D1")
    assert len(train)==len(test)==4 and ref["n_fit"]==6056
    training={cam:np.percentile(P[:,2],[5,50,95],method="linear") for cam,K,D,B,P in train}
    with (d.OUT/"posthoc_train.csv").open() as fp:
        for cam,n,*q in list(csv.reader(fp))[1:]:
            np.testing.assert_allclose(training[cam],np.array(q,float),rtol=0,atol=1e-10)
    data={c[0]:features(c,ref) for c in test}
    assert all(ref["sha256"][k]==v for k,v in d.FILES.items())
    return ref,training,test,data

def auc(loss,signal):
    # Mid-ranks, ties count as half. Diagnostic only; no threshold selection.
    n=loss.sum()
    if not n or n==len(loss):return ""
    _,inverse,counts=np.unique(signal,return_inverse=True,return_counts=True)
    ranks=(np.cumsum(counts)-(counts-1)/2)[inverse]
    return float((ranks[loss].sum()-n*(n+1)/2)/(n*(len(loss)-n)))

def evaluate(quantiles,res,K,D,W,H,fraction):
    # Side is the side REMOVED, as in the published post-hoc table.
    sides=["none"] if fraction==1 else ["left","right"]
    full=res[1.,"none"]
    ids=full[:,0]
    for s in sides:ids=np.intersect1d(ids,res[fraction,s][:,0])
    base=full[np.isin(full[:,0],ids)]
    np.testing.assert_array_equal(base[:,0],ids)
    low,median,high=quantiles
    blocks=[]
    for s in sides:
        m=res[fraction,s]
        cut=m[np.isin(m[:,0],ids)]
        np.testing.assert_array_equal(cut[:,0],ids)
        pred=d.predict(K,D,cut[:,1:5],W,H,s)["height_intact_edge"]
        z=K[0,0]*H/cut[:,4]
        np.testing.assert_allclose(z,pred[:,2],rtol=0,atol=1e-12)
        ray=pred/z[:,None]
        gated,flag=depth_policy(z,quantiles)
        limits=np.clip(z,low,high)
        np.testing.assert_allclose(gated,np.where(flag,median,limits),rtol=0,atol=1e-12)
        # Evaluation only from this line onwards.
        np.testing.assert_allclose(base[:,5:],cut[:,5:],rtol=0,atol=1e-12)
        ref=cut[:,5:]
        loss=cut[:,4] < .80*base[:,4]
        opts=(np.full_like(z,median),limits,z,K[0,0]*H/base[:,4],gated)
        errs=[100*np.linalg.norm(ref-ray*depth[:,None],axis=1) for depth in opts]
        blocks.append(np.column_stack([*errs,flag,loss,z/high]))
    return np.stack(blocks,axis=1),sides

def summarize(x,eligible,opportunities):
    # Mean errors average the two directions before counting camera frames.
    assert x.ndim==3 and np.isfinite(x).all()
    errors=x[:,:,:5].mean(axis=1)
    mid,clip,raw,restore,gated=errors.mean(axis=0)
    flags=x[:,:,5].reshape(-1).astype(bool)
    loss=x[:,:,6].reshape(-1).astype(bool)
    n=len(flags)
    tp=int(np.count_nonzero(flags&loss)); fp=int(np.count_nonzero(flags&~loss))
    fn=int(np.count_nonzero(~flags&loss)); tn=int(np.count_nonzero(~flags&~loss))
    assert tp+fp+fn+tn==n
    assert n==len(x)*x.shape[1]
    vals=dict(camera_opportunities=opportunities,eligible_camera_frames=eligible,
        paired_camera_frames=len(x),paired_coverage=len(x)/eligible,
        height_cm=raw,median_cm=mid,clip_cm=clip,policy_cm=gated,
        clip_minus_policy_cm=clip-gated,median_minus_policy_cm=mid-gated,
        paired_median_policy_cm=np.median(errors[:,4]),
        paired_p95_policy_cm=np.percentile(errors[:,4],95),
        directional_observations=n,flags=tp+fp,losses=tp+fn,
        tp=tp,fp=fp,fn=fn,tn=tn,
        precision=tp/(tp+fp) if tp+fp else "",
        recall=tp/(tp+fn) if tp+fn else "",
        false_positive_rate=fp/(fp+tn) if fp+tn else "",
        auc_ratio=auc(loss,x[:,:,7].reshape(-1)))
    return vals,(mid,clip,raw,restore)

def run():
    ref,train,cams,data=load()
    ctrl={}
    with (d.OUT/"posthoc.csv").open() as fp:
        for f,c,n,*values in list(csv.reader(fp))[1:]:
            ctrl[float(f),c]=(int(n),np.array(values,float))
    rows=[];directional=[]
    for f in LEVELS:
        blocks={}
        for cam,K,D,B,P in cams:
            x,sides=evaluate(train[cam],data[cam],K,D,ref["W"],ref["H"],f)
            blocks[cam]=(len(B),x)
        blocks["pooled"]=sum(k for k,x in blocks.values()),np.concatenate([x for k,x in blocks.values()])
        for cam,(n,x) in blocks.items():
            opportunities=1511*(4 if cam=="pooled" else 1)
            item,vals=summarize(x,n,opportunities)
            assert ctrl[f,cam][0]==len(x)
            np.testing.assert_allclose(vals,ctrl[f,cam][1],rtol=0,atol=1e-7)
            rows.append(dict(fraction=f,camera=cam,**item))
            if f<1:
                for i,s in enumerate(sides):
                    item_s,_=summarize(x[:,i:i+1,:],n,opportunities)
                    directional.append(dict(fraction=f,camera=cam,removed_side=s,**item_s))
            if cam=="pooled":
                print("pooled",f,item,flush=True)
    for name,items in [("policy.csv",rows),("policy_side.csv",directional)]:
        with (d.OUT/name).open("w",newline="") as fp:
            writer=csv.DictWriter(fp,fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(items)
    print("All 20 post-hoc counts and 80 control means reproduced within 1e-7 cm.")

if __name__=="__main__":run()

