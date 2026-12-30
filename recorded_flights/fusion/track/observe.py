"""Paint opaque interior panels derived from the previous frame only. Recompute foreground, RGB and flow."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,os,sys,hashlib,time
import numpy as np,pandas as pd,cv2
from prepare import ROOT,PRIVATE,DATA
from measure import segment,plate,describe
cv2.setNumThreads(1)
ID=['air','seq','idx','episode','rank','frame','stamp','t']
WH=(1920,1080)
CONDITIONS=('clean','narrow','wide')
def detect(im,bg):
    z=segment(im,bg,0)
    region=np.zeros(im.shape[:2],np.uint8)
    info=dict(raw_return=0,returned=0,pixels=0)
    if z is not None:
        cut,x,y,side=z
        h,w=cut.shape
        n=int(cut.sum())
        info.update(raw_return=1,pixels=n)
        if n>=128 and min(w,h)>=8:
            region[y:y+h,x:x+w]=cut*255
            info.update(returned=1,u=x+(w-1)*.5,v=y+(h-1)*.5,w=w,h=h,side=side,
                        clear=int(min(x,1920-x-w,y,1080-y-h)>5),**describe(cut,side))
    return info,region
def panel(prev,kind):
    # Raw image coordinates only. No pose, current image or future image.
    u=prev.get('u',960);v=prev.get('v',540);w=prev.get('w',240)
    if kind=='narrow':
        # Opaque post. Covers the central part of the previous detection.
        width=int(np.clip(round(.4*w),36,420));height=650
        x=round(u-.5*width);y=round(v-.5*height)
    else:
        # Fixed pane with a coarse grid position so its center does not encode an exact prediction.
        width,height=1056,744
        x=round(u/240.)*240-528
        y=round(v/160.)*160-372
    x=int(np.clip(x,8,1920-8-width))
    y=int(np.clip(y,8,1080-8-height))
    return x,y,x+width,y+height
def paint(im,box):
    x,y,r,b=box
    assert 0<x<r<1920 and 0<y<b<1080
    out=im.copy()
    # Opaque painted sheet, slate surface with edge trims. No unoccluded RGB in the panel.
    out[y:b,x:r]=(147,117,85)
    out[y:b,x:x+5]=(114,95,69)
    out[y:b,r-5:r]=(177,146,116)
    return out
def flow(a,b,region):
    # Sparse motion of points from the PREVIOUS visible mask (no current visibility mask).
    invalid=dict(nflow=0,du=np.nan,dv=np.nan)
    pts=cv2.goodFeaturesToTrack(a,100,.01,5,mask=region,blockSize=5)
    if pts is None or len(pts)<5:return invalid
    opts=dict(winSize=(19,19),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.03))
    nxt,st,e=cv2.calcOpticalFlowPyrLK(a,b,pts,None,**opts)
    rev,s,_=cv2.calcOpticalFlowPyrLK(b,a,nxt,None,**opts)
    good=((st[:,0]>0)&(s[:,0]>0)&(e[:,0]<20)&(np.linalg.norm(rev[:,0]-pts[:,0],axis=1)<1.5))
    delta=(nxt[:,0]-pts[:,0])[good]
    if len(delta)<5:return invalid
    h=np.median(delta,axis=0)
    near=np.linalg.norm(delta-h,axis=1)<=5
    if near.sum()<5:return invalid
    x,y=np.median(delta[near],axis=0)
    return dict(nflow=int(near.sum()),du=float(x),dv=float(y))
def episode(job):
    prefix,rows,paths=job
    init=rows[0]
    bg=plate(init['air'],init['seq'][:2])
    clean=[]; masks=[];gray=[];meas=[]; blind=[]; tracks=[]; regions=[]
    outputs=[]
    def add(i,kind,im,m,record):
        k=prefix+len(outputs)
        info={z:rows[i][z] for z in ID}
        meas.append(dict(view=k,**info,condition=kind,**record))
        outputs.append((k,cv2.resize(im,(384,216),interpolation=cv2.INTER_AREA)[:,:,::-1].copy(),
                            cv2.resize(m,(192,108),interpolation=cv2.INTER_AREA)))
        return k
    for i,row in enumerate(rows):
        assert i==row['frame']
        buf=paths[row['air'],row['file']].read_bytes()
        assert hashlib.sha256(buf).hexdigest()==row['sha256']
        im=cv2.imdecode(np.frombuffer(buf,np.uint8),1)
        assert im.shape==bg.shape==(1080,1920,3)
        rec,m=detect(im,bg)
        clean.append(im);masks.append(m);gray.append(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        add(i,'clean',im,m,rec)
    for mode in CONDITIONS:
        if mode!='clean':
            box=panel(meas[3],mode)
            screen=paint(bg,box)
        for i,row in enumerate(rows):
            f=gray[i];m=masks[i];k=prefix+i
            if 4<=i<=6 and mode!='clean':
                im=paint(clean[i],box)
                f=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
                obs,m=detect(im,screen)
                k=add(i,mode,im,m,obs)
                raw,_=detect(im,bg)
                blind.append(dict(view=k,**raw))
                x,y,r,b=box
                n=meas[i]['pixels']
                covered=int(np.count_nonzero(masks[i][y:b,x:r]))
                assert 0<=covered<=n
                proj=int(x<=row['x_min'] and r>row['x_max'] and y<=row['y_min'] and b>row['y_max'])
                regions.append(dict(view=k,x0=x,y0=y,x1=r,y1=b,covered=covered,pixels_clean=n,
                   loss=(covered/n if n and meas[i]['returned'] else np.nan),covers_box=proj))
            mot=flow(prev,f,pmask) if i else dict(nflow=0,du=np.nan,dv=np.nan)
            tracks.append(dict(episode=row['episode'],frame=i,arm=mode,view=k,**mot))
            prev,pmask=f,m
    return meas,blind,tracks,regions,outputs
def sources(manifest):
    alt={}
    for sub,file in [('gate/mav','gate/mav/manifest.csv'),('rgb','rgb/train_manifest.csv'),('height/mavfresh','height/mavfresh/donors.csv')]:
        for r in pd.read_csv(ROOT/file).itertuples():
            alt[r.air,r.file]=ROOT/sub/'internal/raw'/r.air/'JPEGImages'/r.file
    paths={}
    for r in manifest.itertuples():
        key=r.air,r.file
        paths[key]=alt.get(key,DATA/r.air/'JPEGImages'/r.file)
    # Additional source candidates from earlier checks can also live in a private cache.
    for key in set(paths)-set(alt):
        if paths[key].exists():continue
        import prepare
        paths[key]=prepare.image_path(dict(air=key[0],file=key[1]))
    return paths
def write(rows,p):
    tmp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False)
    os.replace(tmp,p)
def run(rank,workers,replay=False):
    start=time.time()
    man=pd.read_csv(PRIVATE/'manifest.csv')
    man=man[man['rank']<=rank].sort_values(['rank','air','seq','frame'])
    assert man['rank'].max()==rank
    assert (man.groupby('episode').size()==9).all()
    n=man.episode.nunique()*15
    # Arrays are written atomically. The order is stable under extension to later ranks.
    dest=PRIVATE if rank==3 else PRIVATE/f'rank{rank}'
    if replay:dest=dest/'replay'
    dest.mkdir(exist_ok=True,parents=True)
    paths=sources(man)
    print('begin',rank,n,'views',round(time.time()-start,1),'s',flush=True)
    rgb=np.zeros((n,216,384,3),dtype=np.uint8);masks=np.zeros((n,108,192),dtype=np.uint8)
    batches=[]; views=[]; blind=[]; streams=[]; panels=[]
    for i,(_,batch) in enumerate(man.groupby('episode',sort=False)):
        batches.append((i*15,batch.to_dict('records'),paths))
    with ThreadPoolExecutor(workers) as pool:
        for obs,raw,tracks,rect,out in pool.map(episode,batches):
            for k,im,m in out:rgb[k]=im;masks[k]=m
            views+=obs;blind+=raw;streams+=tracks;panels+=rect
            if len(views)%150==0:
                print('made',len(views),'views',round(time.time()-start,1),'s',flush=True)
    df=pd.DataFrame(views)
    assert np.array_equal(df.view.to_numpy(),np.arange(n))
    assert np.array_equal(masks.any(axis=(1,2)),df.returned>0)
    d=man[['air','seq','idx','frame']].merge(pd.read_csv(ROOT/'gate/measured.csv.gz').query("role=='test' and fraction==1"),on=['air','seq','idx'])
    d=d.merge(df[df.condition=='clean'],on=['air','seq','idx','frame'],suffixes=('_gate',''))
    assert (d.frame==4).sum()==man.episode.nunique()
    np.testing.assert_allclose(d[['u_gate','v_gate','w_gate','h_gate']],d[['u','v','w','h']])
    for key,v in [('mask',masks),('rgb',rgb)]:
        tmp=dest/f'{key}.tmp.npy'
        fp=np.lib.format.open_memmap(tmp,mode='w+',shape=v.shape,dtype=v.dtype)
        fp[:]=v
        fp.flush()
        del fp
        os.replace(tmp,dest/f'{key}.npy')
    for key,records in [('panels',panels),('streams',streams),('blind',blind),('views',views)]:
        write(records,dest/f'{key}.csv')
    print('overlap checked',len(d),df.groupby('condition').returned.agg(['size','sum']),flush=True)
    print(df.merge(pd.DataFrame(panels),on='view').groupby('condition').agg({'loss':['min','median','mean','max'],'covers_box':'sum'}),flush=True)
    (dest/'ready.txt').write_text(str(n)+'\n')
    print('ready',n,'elapsed',round(time.time()-start,1),'s',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--rank',type=int,default=3,choices=(1,2,3))
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--wait',action='store_true')
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    if args.wait:
        for check in range(240):
            file=PRIVATE/'manifest.csv'
            if file.is_file() and pd.read_csv(file)['rank'].max()>=args.rank:break
            time.sleep(8)
        else:raise TimeoutError('Source manifest missing')
    run(args.rank,args.workers,args.replay)
