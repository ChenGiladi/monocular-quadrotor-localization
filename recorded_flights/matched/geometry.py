"""Decoding and reference geometry shared by both held-out tests."""
from train import D,INT,update
import sys,cv2,numpy as np,itertools
R=D.parent
sys.path[:0]=[str(R/'ends'),str(R)]
import trial as t

def centers(air,p,K=t.K,dist=t.D,width=1920,height=1080):
    pts=np.array(list(itertools.product(*t.LIMITS[air])))
    xy=p.reshape(-1,8,2).astype('f')
    ratio=640/width
    xy[:,:,1]-=(640-round(height*ratio))//2
    xy/=ratio
    ans=np.full((len(xy),3),np.nan)
    for k,pix in enumerate(xy.astype('d')):
        if not np.isfinite(pix).all():continue
        try:
            ok,rv,tv=cv2.solvePnP(pts,pix,K,dist,flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                rv,tv=cv2.solvePnPRefineLM(pts,pix,K,dist,rv,tv)
                center=tv[:,0]+cv2.Rodrigues(rv)[0]@pts.mean(0)
                if np.isfinite(center).all():ans[k]=center
        except cv2.error:pass
    return ans
def adapt(air,fold,g,x,p):
    with np.load(INT/(air+'_weights_'+fold+'.npz'),allow_pickle=False) as params:
        return update(g,x,p,params)
def directions(g,alpha,K=t.K,dist=t.D):
    u=g.u+g.side*np.maximum(0,alpha*g.h-g.w)/2
    rays=cv2.undistortPoints(np.column_stack([u,g.v]).astype('d').reshape(-1,1,2),K,dist)
    return np.column_stack([rays.reshape(-1,2),np.ones(len(g))])

