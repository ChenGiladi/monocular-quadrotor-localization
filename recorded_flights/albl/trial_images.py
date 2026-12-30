"""Exploratory 2-D center recovery on Dataset 3 camera 5. Predictions never read labels.
Run before score_images.py. Source images and continuous predictions stay local.
"""
from pathlib import Path
import math, csv, zlib
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parent
VIDEO=ROOT/'internal/dataset3/cam5/cam5.mp4'
PRED=ROOT/'internal/predictions.csv'
N=28080
H,W=432,1920
K=cv2.getStructuringElement(cv2.MORPH_RECT,(81,81))
SPLIT=N//2
FRACTIONS=(.75,.50,.25)

def detect(g):
    """Largest sum of positive dark contrast in the upper sky. Coordinates local."""
    residual=cv2.morphologyEx(g,cv2.MORPH_BLACKHAT,K)
    n,labels,stats,_=cv2.connectedComponentsWithStats((residual>=30).astype('uint8'),8)
    if n<=1:
        return None
    sums=np.bincount(labels.ravel(),weights=residual.ravel(),minlength=n)
    sums[stats[:,4]<8]=0
    sums[0]=0
    if not sums.any():
        return None
    return tuple(map(int,stats[sums.argmax(),:4]))

def infer(g,aspect):
    """Use only supplied pixels and a single scalar determined on a prior block."""
    d=detect(g)
    if d is None:
        return None
    x,y,w,h=d
    mid=x+(w-1)*.5
    col=mid
    touch_L=(x==0)
    touch_R=(x+w==g.shape[1])
    code='neither'
    if touch_L and not touch_R:
        col=x+w-1-(aspect*h-1)*.5
        code='right'
    if touch_R and not touch_L:
        col=x+(aspect*h-1)*.5
        code='left'
    if touch_R and touch_L:
        code='both'
    return (x,y,w,h,mid,y+(h-1)*.5,col,code)

def trials(g,d):
    """The benchmark, never the estimator, uses a full detection to define the crop."""
    x,y,w,h=d[:4]
    for frac in FRACTIONS:
        keep=max(1,int(math.floor(frac*w+.5)))
        if keep>=w:
            continue
        yield 'left',frac,0,g[:,:x+keep].copy()
        yield 'right',frac,x+w-keep,g[:,x+w-keep:].copy()

def full_ok(d):
    if d is None:
        return False
    x,y,w,h=d[:4]
    return x>=5 and y>=5 and x+w<=W-5 and y+h<=H-5 and w>=4 and h>=2

def run():
    cv2.setNumThreads(1)
    cap=cv2.VideoCapture(str(VIDEO))
    assert cap.isOpened()
    assert [int(cap.get(k)) for k in (cv2.CAP_PROP_FRAME_COUNT,cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT)]==[N,W,1080]
    ratios=[]
    aspect=None
    names=['frame','phase','retained','fraction','origin','aspect','x','y','w','h','mid','v','edge','surviving']
    with PRED.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(names)
        for i in range(1,N+1):
            assert cap.grab()
            if i%10:
                continue
            ok,img=cap.retrieve()
            assert ok
            g=cv2.cvtColor(img[:H],cv2.COLOR_BGR2GRAY)
            if i<=SPLIT:
                d=detect(g)
                if full_ok(d):
                    ratios.append(d[2]/d[3])
                out.writerow([i,'cal','both',1,0,'',*(d or ('',)*4),'','','',''])
                continue
            if aspect is None:
                aspect=float(np.median(ratios))
                assert np.isfinite(aspect) and aspect>0
                print('Calibration n',len(ratios),'aspect',aspect,flush=True)
            d=infer(g,aspect)
            out.writerow([i,'test','both',1,0,aspect,*(d or ('',)*8)])
            if full_ok(d):
                for side,frac,offset,crop in trials(g,d):
                    pred=infer(crop,aspect)
                    out.writerow([i,'test',side,frac,offset,aspect,*(pred or ('',)*8)])
            if i%2000==0:
                print(i,flush=True)
    assert not cap.grab()
    cap.release()

if __name__=='__main__':
    run()

