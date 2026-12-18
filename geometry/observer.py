"""Single-frame simulation observer. Uses RGB and K only at run time.
Metric scale comes from nominal box and arm dimensions. Coordinates right, down,
forward. Assumes an approximately level camera, axis-aligned target, red paint
and stronger illumination of the facing surface than of the lateral surface.
"""
import numpy as np
import cv2


def _component(mask):
    n, label, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n>1:
        j = 1 + np.argmax(stats[1:,cv2.CC_STAT_AREA])
        if stats[j,cv2.CC_STAT_AREA] >= 5:
            return label == j
    return np.zeros(mask.shape, bool)


def _bright(rgb):
    r,g,b = np.moveaxis(np.asarray(rgb, np.float32),-1,0)
    return (r>65) & (r>1.65*g+10) & (r>1.55*b+10)


def _red(rgb):
    r,g,b = np.moveaxis(np.asarray(rgb, np.float32),-1,0)
    return _bright(rgb) | ((r>=9) & (r>2.65*g) & (r>2.7*b))


def shadow_mask(rgb):
    """5-pixel largest component with high-chroma shaded red allowed."""
    return _component(_red(rgb))


def _simple(mask,K):
    v,u=np.nonzero(mask)
    w,h=np.ptp(u)+1,np.ptp(v)+1
    ray=np.array([((u.min()+u.max())*0.5-K[0,2])/K[0,0],
                  ((v.min()+v.max())*0.5-K[1,2])/K[1,1],1.])
    return (ray*K[0,0]*0.61/w, ray*(0.22+K[1,1]*0.14/h))


def _support(im,mask,K):
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    a,b=.22,.07
    # Reflect so that the inner edge is at the left.
    sign=1.
    if np.mean(np.nonzero(mask)[1])<cx:
        im=im[:,::-1];mask=mask[:,::-1]
        cx=mask.shape[1]-1-cx
        sign=-1.
    bright=_bright(im)&mask
    u=np.where(mask.any(0))[0]
    ht=mask.sum(0).astype(float)
    count=bright.sum(0)
    high=np.percentile(ht[u],90)
    # A very wide narrow component at close range can be the cross-arm alone.
    # Estimate its range from the visible diameter and use any visible end.
    span=u[-1]-u[0]+1
    if span>.65*mask.shape[1] and span>4.5*np.median(ht[u])*fx/fy:
        z=.05*fy/np.median(ht[u])
        x=0.
        if u[0]>0:
            x=(u[0]-.5-cx)*z/fx+.305
        elif u[-1]<mask.shape[1]-1:
            x=(u[-1]+.5-cx)*z/fx-.305
        y=(np.median(np.nonzero(mask)[0])-cy)*z/fy
        return np.array([sign*x,y,z])
    body=np.where(ht>=high*.56)[0]
    face=np.where((count>=high*.56)&(count>=ht*.56))[0]
    if not body.size:body=u
    l,r=body[0], body[-1]
    hface=np.mean(ht[face]) if len(face) else high
    if not len(face):
        # Side alone. Its height at coordinate u gives x-a, rear edge gives z+a.
        cols=body[body>cx+1]
        if len(cols) and l>cx+1:
            dx=np.median(2*b*fy*(cols-cx)/(fx*ht[cols]))
            zz=fx*dx/max(.5,l-.5-cx)-a
            x=dx+a
            z=max(.1,zz)
        else:
            z=fy*2*b/max(1.,high)+a
            x=z*(np.mean(u)-cx)/fx
        yc=np.mean(np.nonzero(mask)[0])
        y=(yc-cy)*z/fy
        return np.array([sign*x,y,z])
    # A projected vertical edge u implies X = (u-cx)(Z+dz)/fx - dx.
    rows=[]
    def edge(col,dx,dz,sd=.33):
        slope=(col-cx)/fx
        rows.append([1.,-slope,slope*dz-dx,sd])
    def clear(col,delta):
        j=col+delta
        if not 0<=j<mask.shape[1]:return False
        pix=im[mask[:,col],j].astype(float)
        return not ((pix[:,0]>3)&(pix[:,0]>pix[:,1])&(pix[:,1]>=pix[:,2])).mean()>.6
    li=face[0];ri=face[-1]
    if li>l or clear(li,-1):edge(li-.5,-a,-a)
    if clear(ri,1) and (ri-li+1) >= .75*(a/b)*hface*fx/fy:edge(ri+.5,a,-a)
    if l<li and l>0:
        edge(l-.5,-a,a)
    # Lateral capsule outer support from the radius in ray-normal coordinates.
    for j,d in ((u[0],-1),(u[-1],1)):
        if (j<l or j>r) and clear(j,d):
            uu=j+.5*d
            dx=d*(.28+.025*np.hypot(1.,(uu-cx)/fx))
            edge(uu,dx,0.,.43)
    rows.append([0,hface/fy,2*b+a*hface/fy,.48])
    if len(rows)<2:edge(l-.5,-a,-a,1)
    m=np.asarray(rows)
    w=1/m[:,3]
    x,z=np.linalg.lstsq(m[:,:2]*w[:,None],m[:,2]*w,rcond=None)[0]
    if z<=a:
        z=a+2*b*fy/hface
        x=(np.mean(face)-cx)*(z-a)/fx
    yc=np.mean(np.nonzero(mask[:,face])[0])
    y=(yc-cy)*(z-a)/fy
    return np.array([sign*x,y,z])



def _box_controls(mask,K):
    """Linear tight-box translation controls with fixed orientation.

    For a ray coordinate q and support direction d = -1 or 1,
    centre[j] - q*Z = -d*h_j(q), where h is the support function.
    This is the known-orientation special case of box projection, not
    the learned orientation and dimensions pipeline of Mousavian et al.
    """
    v,u=np.nonzero(mask)
    rows=[]; rhs=[]; inner=[]
    for axis,arr,bound in ((0,u,mask.shape[1]),(1,v,mask.shape[0])):
        for direction,j in ((-1,arr.min()),(1,arr.max())):
            q=(j+.5*direction-K[axis,2])/K[axis,axis]
            rows.append([float(axis==0),float(axis==1),-q])
            inner.append(0<j<bound-1)
            body=(.22 if axis==0 else .07)+.22*abs(q)
            outer=(.305 if axis==0 else .07)+.305*abs(q)
            arm=.28*max(float(axis==0),abs(q))+.025*np.hypot(1.,q)
            rhs.append([-direction*h for h in (body,outer,max(body,arm))])
    A,B=np.array(rows),np.array(rhs)
    def solve(A,B):
        return np.linalg.lstsq(A,B,rcond=None)
    coeffs=solve(A,B)[0]
    corrected=coeffs[:,2]
    if not all(inner) and sum(inner)>=3:
        sol,_,rank,_=solve(A[inner],B[inner,2])
        if rank==3 and sol[2]>0:
            corrected=sol
    return dict(box_body=coeffs[:,0],box_outer=coeffs[:,1],
                box_union=coeffs[:,2],box_censored=corrected)


def _face(im,mask,K,fallback):
    """Frontal-rectangle ranging with height fallback for narrow/absent faces."""
    fx,fy,cx,cy=K[0,0],K[1,1],K[0,2],K[1,2]
    ht=mask.sum(0)
    high=np.percentile(ht[ht>0],90)
    n=(_bright(im)&mask).sum(0)
    idx=np.where((n>=high*.56)&(n>=ht*.56))[0]
    if not len(idx):
        return fallback
    width=idx[-1]-idx[0]+1
    height=np.mean(ht[idx])
    clipped=idx[0]==0 or idx[-1]==mask.shape[1]-1 or width<.75*(.44/.14)*height*fx/fy
    d=.14*fy/height if clipped else .44*fx/width
    yc=np.mean(np.nonzero(mask[:,idx])[0])
    return np.array([(.5*(idx[0]+idx[-1])-cx)*d/fx,(yc-cy)*d/fy,d+.22])


def support_only(rgb,K,require_bright=True):
    """Standalone path for latency including the common detector."""
    if require_bright and not _component(_bright(rgb)).any():
        return None
    mask=shadow_mask(rgb)
    if not mask.any():
        return None
    return _support(rgb,mask,np.asarray(K,float))


def predict(rgb,K,require_bright=True):
    """Return None on non-detection. The same detection gate applies to all arms."""
    K=np.asarray(K,float)
    bright=_component(_bright(rgb))
    if require_bright and not bright.any():return None
    mask=shadow_mask(rgb)
    if not mask.any():return None
    w,h=_simple(bright if bright.any() else mask,K)
    ws,hs=_simple(mask,K)
    return dict(width=w,height=h,shadow_width=ws,shadow_height=hs,
                **_box_controls(mask,K),face_width=_face(rgb,mask,K,hs),
                support=_support(rgb,mask,K))

