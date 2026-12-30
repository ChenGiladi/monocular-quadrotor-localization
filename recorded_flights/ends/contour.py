'''Describe one silhouette in its tight detected window. Labels are computed separately.'''
import numpy as np

def describe(mask,side):
    '''Positive side = right border contact. Orient x so the contacted side is on the right.'''
    assert side in (-1,0,1)
    m=mask[:,::-1] if side==-1 else mask
    h,w=m.shape
    y,x=np.nonzero(m)
    assert len(x)
    out={'ratio':w/h,'touch':int(side!=0)}
    for name,r in [('up',m),('dn',m[::-1])]:
        for pct in [5,20]:
            b=r[:max(1,(h*pct+99)//100)]
            v,u=np.nonzero(b)
            key=f'{name}{pct}_'
            if len(u):
                out.update({key+'gap':(w-1-int(u.max()))/w,key+'far':int(u.min())/w,
                    key+'mass':len(u)/b.size,key+'center':(u.mean()+.5)/w,
                    key+'wall':(u>=w-max(1,(w+19)//20)).mean()})
            else:
                for term in ('gap','far','mass','center','wall'):out[key+term]=-1.
    out.update(area=len(x)/(w*h),mx=(x.mean()+.5)/w,my=(y.mean()+.5)/h,
               sx=x.std()/w,sy=y.std()/h)
    return out

def lost(full,x0,y0,mask,x1,y1):
    '''A band is retained if at least one registered foreground pixel survives in the new component.'''
    h,w=full.shape
    dh,dw=mask.shape
    k=(h+19)//20
    a,b=max(x0,x1),min(x0+w,x1+dw)
    def missing(i,j):
        u,v=max(y0+i,y1),min(y0+j,y1+dh)
        if u>=v or a>=b:return 1
        return int(not np.any(np.logical_and(full[u-y0:v-y0,a-x0:b-x0],mask[u-y1:v-y1,a-x1:b-x1])))
    top,bottom=missing(0,k),missing(h-k,h)
    return dict(top=top,bottom=bottom,either=max(top,bottom))
