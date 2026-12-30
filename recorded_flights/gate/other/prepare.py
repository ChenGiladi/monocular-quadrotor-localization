"""Two additional ETH recordings. Select frames before label lookup and repeat mask extraction after every crop."""
import hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from fetch import BASE,CACHE,check,CAL,video
sys.path.insert(0,str(BASE.parents[1]/'ends'))
from contour import describe
cv2.setNumThreads(1)
H,W=1080,1920
KER=cv2.getStructuringElement(cv2.MORPH_RECT,(81,81))

def detect(g,bg,offset):
    residual=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,KER)
    mask=(residual>=30)&(cv2.absdiff(g,bg)>=22)
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
    if n<=1:return None
    sums=np.bincount(labels.ravel(),weights=residual.ravel(),minlength=n)
    sums[stats[:,4]<8]=0
    sums[0]=0
    if not sums.any():return None
    i=int(sums.argmax())
    x,y,w,h=map(int,stats[i,:4])
    side=int(x+w==g.shape[1])-int(x==0)
    result=dict(returned=1,u=x+offset+(w-1)/2,v=y+(h-1)/2,w=w,h=h,side=side)
    result.update(describe(labels[y:y+h,x:x+w]==i,side))
    return x,y,result

def analyze(t):
    idx,g,bg=t
    first=detect(g,bg,0)
    rows=[]
    if first is None:return rows,0,0
    x,y,data=first
    w,h=data['w'],data['h']
    if x<5 or y<5 or x+w>W-5 or y+h>H-5 or w<4 or h<2:return rows,1,0
    rows.append(dict(idx=idx,fraction=1.,keep='both',lo=0,hi=W,**data))
    for f in (.75,.5,.25):
        k=int(np.ceil(w*f))
        for name,lo,hi in [('left',0,x+k),('right',x+w-k,W)]:
            cur=detect(g[:,lo:hi].copy(),bg[:,lo:hi].copy(),lo)
            fields=cur[2] if cur is not None else dict(returned=0)
            rows.append(dict(idx=idx,fraction=f,keep=name,lo=lo,hi=hi,**fields))
    return rows,1,1

def decoded(path,n,indices):
    cap=cv2.VideoCapture(str(path))
    assert cap.isOpened()
    assert [cap.get(k) for k in (7,3,4,5)]==[n,W,H,25]
    for i in range(1,n+1):
        if not cap.grab():raise ValueError((path,i))
        if i not in indices:continue
        ok,frame=cap.retrieve()
        assert ok and frame.shape==(H,W,3)
        yield i,cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    assert not cap.grab()
    cap.release()

def run(k,n):
    camera=json.loads(check(CAL).read_text())
    assert camera['resolution']==[W,H] and camera['fps']==25
    assert 'cam3 - sony5n_1920x1080' in check(f'dataset{k}/cameras.txt').read_text()
    v=video(k)
    sample=set(range(10,n+1,10))
    donors={1+(2*i+1)*n//30 for i in range(15)}
    donors={i+1 if i in sample else i for i in donors}
    assert not donors & sample and len(donors)==15
    bg=np.median(np.stack([g for i,g in decoded(v,n,donors)]),axis=0).astype('uint8')
    sensor=decoded(v,n,sample)
    raw=[];audit=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        while True:
            from itertools import islice
            frame=list(islice(sensor,12))
            if not frame:break
            for (i,g),(rows,found,interior) in zip(frame,pool.map(analyze,[(i,g,bg) for i,g in frame])):
                audit.append(dict(idx=i,found=found,interior=interior,gray_sha256=hashlib.sha256(g).hexdigest()))
                raw.extend(rows)
            if len(audit)%120==0:print(k,'analyzed',len(audit),flush=True)
    # No label is available to analyze() or detect().
    xy=np.loadtxt(check(f'dataset{k}/detections/cam3.txt'),skiprows=1)
    assert xy.shape==(n,3) and np.array_equal(xy[:,0],np.arange(1,n+1))
    metadata=dict(group='eth',seq=f'ETH{k}',frame_width=W,frame_height=H)
    view=pd.DataFrame(raw)
    observations=pd.DataFrame(audit)
    observations['ref_u']=xy[observations.idx-1,1]
    observations['ref_v']=xy[observations.idx-1,2]
    observations['labeled']=((observations.ref_u>0)&(observations.ref_v>0)&(observations.ref_u<W)&(observations.ref_v<H)).astype(int)
    ok=observations[(observations.labeled==1)&(observations.interior==1)]
    m=view.merge(ok[['idx','ref_u','ref_v']],on='idx',how='inner',validate='many_to_one')
    assert len(m)==len(ok)*7
    assert not m.duplicated(['idx','fraction','keep']).any()
    print(k,'attempts',len(observations),'labels',observations.labeled.sum(),'eligible',len(ok),'returns',m.groupby('fraction').returned.sum().to_dict(),flush=True)
    A=camera['K-matrix']
    info=dict(fx=A[0][0],fy=A[1][1],cx=A[0][2],cy=A[1][2],**{f'd{i}':v for i,v in enumerate(camera['distCoeff'])})
    return m.assign(**metadata,**info),observations.assign(**metadata)

if __name__=='__main__':
    a,b=zip(*(run(k,n) for k,n in [(1,4080),(2,4332)]))
    pd.concat(b,ignore_index=True).to_csv(BASE/'selection.csv',index=False)
    pd.concat(a,ignore_index=True).to_csv(BASE/'manifest.csv',index=False)

