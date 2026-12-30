"""Prepare a deterministic order of single-image observations from the earlier panels."""
import numpy as np,pandas as pd,cv2,sys,math,hashlib,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=Path(__file__).resolve().parent
R=D.parent
I=D/'internal/input'
ID=['air','seq','idx']
def ordered():
    df=pd.read_csv(R/'gate/measured.csv.gz')
    assert (df.returned==1).all() and not df.duplicated(ID+['fraction','keep']).any()
    df['measure_row']=df.index
    df['complete']=(df.groupby(ID).idx.transform('size')==7).astype(int)
    def pick(z):
        g=z.sort_values(ID).groupby(ID[:2])
        return z.loc[g.idx.agg(lambda s:s.index[len(s)//2]),ID]
    a=pick(df[(df.complete==1)&(df.fraction==1)])
    b=pick(df[(df.role=='test')&(df.cross==1)])
    assert len(a)==87 and len(b)==41
    first=df.set_index(ID).index.isin(a.set_index(ID).index)
    cross=df.set_index(ID).index.isin(b.set_index(ID).index)
    df['order']=np.select([first&df.fraction.isin([1.,.5]),cross,first],[0,1,2],default=3)
    df=df.sort_values(['order','role']+ID+['fraction','keep'],ascending=[True]*5+[False,True]).reset_index(drop=True)
    assert df.groupby('order').size().tolist()==[261,41,348,7361]
    return df
def inputs():
    sys.path[:0]=[str(R/'gate'),str(R/'ends'),str(R)]
    from measure import plate,segment
    I.mkdir(parents=True,exist_ok=True)
    (D/'internal/maps').mkdir(exist_ok=True)
    df=ordered()
    df.to_csv(I/'order.csv',index=False)
    refs={}
    for manifest,sub in [('follow.csv','rgb'),('height/mavfresh/fresh.csv','height/mavfresh'),('gate/mav/manifest.csv','gate/mav')]:
        for r in pd.read_csv(R/manifest).itertuples():
            refs[r.air,r.seq,r.idx]=(R/sub/'internal/raw'/r.air/'JPEGImages'/r.file,r.sha256)
    def make(job):
        key,g=job
        p,digest=refs[key]
        raw=p.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==digest
        im=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
        b=plate(key[0],key[1][:2])
        q=g[g.fraction==1].iloc[0]
        x=round(q.u-(q.w-1)/2)
        out=[]
        for i,row in g.iterrows():
            m=math.ceil(q.w*row.fraction)
            l=x+int(q.w)-m if row.keep=='right' else 0
            r=x+m if row.keep=='left' else 1920
            u=im.copy()
            u[:,:l]=128
            u[:,r:]=128
            mask,xx,yy,side=segment(im[:,l:r].copy(),b[:,l:r].copy(),l)
            h,w=mask.shape
            assert (h,w,xx+(w-1)*.5,yy+(h-1)*.5,side)==(row.h,row.w,row.u,row.v,row.side)
            mm=np.zeros((1080,1920),np.uint8)
            mm[yy:yy+h,xx:xx+w]=mask*255
            out.append((i,cv2.resize(u,(384,216),interpolation=cv2.INTER_AREA)[:,:,::-1].copy(),cv2.resize(mm,(192,108),interpolation=cv2.INTER_AREA)))
        return out
    for prefix,z in [('core',df.iloc[:650]),('extra',df.iloc[650:])]:
        if prefix=='core':
            rgb=np.empty((650,216,384,3),np.uint8)
            ms=np.empty((650,108,192),np.uint8)
        else:
            full=np.lib.format.open_memmap(I/'rgb.npy',mode='w+',shape=(len(df),216,384,3),dtype=np.uint8)
            masks=np.lib.format.open_memmap(I/'masks.npy',mode='w+',shape=(len(df),108,192),dtype=np.uint8)
            full[:650]=rgb;masks[:650]=ms
            full.flush();masks.flush()
            rgb,ms=full,masks
        count=0
        with ThreadPoolExecutor(5) as pool:
            for batch in pool.map(make,z.groupby(ID,sort=False)):
                for i,im,m in batch:
                    rgb[i]=im;ms[i]=m
                    count+=1
                if count%1000<7:print(prefix,count,flush=True)
        assert count==len(z)
        if prefix=='core':
            np.save(I/'core_masks.npy',ms)
            np.save(I/'ready.npy',rgb)
            os.replace(I/'ready.npy',I/'core.npy')
        else:
            rgb.flush();ms.flush()
        print('ready',prefix,count,flush=True)
    (I/'complete.txt').write_text('8011\n')
if __name__=='__main__':inputs()

