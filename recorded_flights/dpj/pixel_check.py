"""Pixel support test conditional on DPJAIT target windows. Read README.md for scope."""
from pathlib import Path
import cv2,numpy as np,csv,time
import diagnostic as d
FRAC=[(1.,'none')]+[(f,s) for f in [.75,.5,.25] for s in ['left','right']]
def background(cam,path):
    cap=cv2.VideoCapture(str(path))
    frames=[]
    for i in np.linspace(0,int(cap.get(cv2.CAP_PROP_FRAME_COUNT))-1,15).astype(int):
        assert cap.set(cv2.CAP_PROP_POS_FRAMES,int(i))
        ok,im=cap.read()
        assert ok
        frames.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
    cap.release()
    return np.median(np.stack(frames),axis=0).astype(np.uint8)
def measure(roi,base,x0,y0,x,w):
    delta=cv2.absdiff(cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY),base)
    binary=(delta>=22).astype('uint8')
    # Remove isolated residuals without bridging the cut boundary.
    left=x0
    for f,s in FRAC:
        lo=int(round(x+(1-f)*w)) if s=='left' else x0
        hi=int(round(x+f*w)) if s=='right' else x0+roi.shape[1]
        mask=cv2.morphologyEx(binary[:,lo-left:hi-left],cv2.MORPH_OPEN,np.ones((2,2),np.uint8))
        v,u=np.nonzero(mask)
        if len(u)<48:continue
        l,r=np.percentile(u,[1,99])
        t,b=np.percentile(v,[1,99])
        if min(r-l+1,b-t+1)<5:continue
        yield (f,s),[lo+l-.5,y0+t-.5,r-l+1,b-t+1]

def video(s,cam_info,train=False):
    cam,K,D,B,P=cam_info
    path=d.inp(d.SRC/s/f'{cam}.avi')
    bg=background(cam,path)
    cap=cv2.VideoCapture(str(path))
    assert (cap.get(cv2.CAP_PROP_FPS),cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT))==(25,1924,1082)
    res={key:[] for key in FRAC}
    j=0
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        assert cap.grab()
        if j>=len(B) or int(B[j,0])!=i:continue
        ok,im=cap.retrieve()
        assert ok
        _,x,y,w,h=B[j].astype(int)
        x0=max(0,x-24);y0=max(0,y-24)
        win=np.s_[y0:y+h+24,x0:x+w+24]
        for key,box in measure(im[win],bg[win],x0,y0,x,w):
            res[key].append([i,*box,*P[j]])
            if train:break
        j+=1
    assert j==len(B)
    cap.release()
    print(s,cam,len(B),[len(v) for v in res.values()],flush=True)
    return cam,K,D,len(B),{k:np.array(v) for k,v in res.items()}

def run():
    cal,_=d.extract('R02_D1')
    test,_=d.extract('R03_D1')
    train=[]
    for c in cal:
        cam,K,D,n,res=video('R02_D1',c,True)
        a=res[(1.,'none')]
        train.append((cam,K,D,a[:,:5],a[:,5:]))
    W,H=d.scale(train)
    print('Medians (m)',W,H,flush=True)
    out=[video('R03_D1',c) for c in test]
    table=[]
    for f in (1.,.75,.50,.25):
        pool={}
        for cam,K,D,n,res in out:
            sides=['none'] if f==1 else ['left','right']
            ids=np.arange(1511)
            for side in sides:ids=np.intersect1d(ids,res[f,side][:,0])
            both={}
            for side in sides:
                a=res[f,side]
                a=a[np.isin(a[:,0],ids)]
                assert np.array_equal(a[:,0],ids)
                P=a[:,5:]
                for method,pred in d.predict(K,D,a[:,1:5],W,H,side).items():
                    err=np.linalg.norm(P-pred,axis=1)*100
                    ang=np.degrees(np.arctan2(np.linalg.norm(np.cross(P,pred),axis=1),(P*pred).sum(1)))
                    both.setdefault(method,[]).append(np.stack((err,ang),axis=1))
            for method,arr in both.items():
                pair=np.mean(arr,axis=0)
                pool.setdefault(method,[]).append(pair)
                table.append([f,cam,method,n,*d.measures(*pair.T)])
        for method,data in pool.items():
            both=np.vstack(data)
            table.append([f,'pooled',method,sum(c[3] for c in out),*d.measures(*both.T)])
            print(table[-1],flush=True)
    with (d.OUT/'pixels.csv').open('w',newline='') as fh:
        w=csv.writer(fh)
        w.writerow(['retained_fraction','camera','method','eligible','n_observations','mean_error_cm','median_error_cm','p95_error_cm','mean_bearing_error_deg'])
        w.writerows(table)
    (d.OUT/'pixel_audit.json').write_text(d.json.dumps(dict(W=float(W),H=float(H),n_fit=sum(len(c[3]) for c in train),sha256=d.FILES),indent=2)+'\n')
if __name__=='__main__':run()
