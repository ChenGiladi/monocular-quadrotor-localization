"""Select disjoint interior MAV6D windows, verify source labels, retrieve missing pairs privately."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
import argparse,sys,time,threading
import cv2,numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PRIVATE=HERE/'internal'
sys.path[:0]=[str(ROOT),str(ROOT/'gate')]
import trial as tr
from sample_rgb import sha,get_session
from check_sequences import project
DATA=PRIVATE/'raw'
POOLS=[ROOT/d/'internal/raw' for d in ['gate/mav','rgb','height/mavfresh']]+[DATA]
LOCAL=threading.local()
def paths(row):
    for folder,ext in [('JPEGImages','.jpg'),('labels','.txt')]:
        rel=(Path(row['air'])/folder/row['file']).with_suffix(ext)
        assert not rel.is_absolute() and '..' not in rel.parts
        p=next((base/rel for base in POOLS if (base/rel).is_file()),DATA/rel)
        yield p,rel
def image_path(row):
    return next(paths(row))[0]
def select(limit=3):
    old=pd.read_csv(ROOT/'gate/mav/manifest.csv')
    orig=pd.read_csv(ROOT/'gate/measured.csv.gz')
    keep=orig[(orig.role=='test')&(orig.uniform==1)&(orig.fraction==1)&(orig.clear==1)&(orig.cross==0)]
    assert len(keep)==451 and set(zip(keep.air,keep.seq))==set(zip(old.air,old.seq))
    assert sha((tr.CTU/'internal/data_and_runs.tar.gz').read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    poses=tr.read_archive()
    names={}
    for air,digest in [('mavic2','66088373b8d1b0a53f546527b5b81c2a127774af3178c804657c9c14e9c131e7'),('phantom4','2f73d45b6824c35be68ef6a43e2b58c5578bb885cff15c781ecebff227de715a')]:
        f=tr.DATA/air/'train.txt'
        assert sha(f.read_bytes())==digest,(air,sha(f.read_bytes()))
        names[air]={n.strip().split('JPEGImages/')[-1] for n in f.read_text().splitlines() if n.strip()}
    out=[]; logs=[]
    for (a,s),g in keep.groupby(['air','seq']):
        v=poses[a,s]
        files=sorted([x for x in names[a] if x.startswith(s+'/')],key=lambda x:int(Path(x).stem))
        n=len(files)
        assert n==len(v['t'])
        for r in old[(old.air==a)&(old.seq==s)].itertuples():
            assert files[r.idx]==r.file
        ts=np.array([int(Path(x).stem) for x in files],np.int64)
        dt=np.diff(v['t'])
        assert np.all(dt>0) and np.all(np.diff(ts)>0)
        pos=np.array(v['pos']); q=np.array(v['quat'])
        uv=project(a,pos,q)
        edge=((uv[:,1:]<0)|(uv[:,1:]>=[1920,1080])).any(axis=(1,2))
        cand=[]
        for i in sorted(g.idx):
            state='valid'
            if i<4 or i+4>=n:state='end'
            elif edge[i-4:i+5].any():state='edge'
            elif dt[i-4:i+4].max()>.12:state='gap'
            logs.append(dict(air=a,seq=s,idx=i,status=state))
            if state=='valid':cand.append(i)
        if not cand:
            print('no nine-frame window',a,s,n,Counter(r['status'] for r in logs if r['air']==a and r['seq']==s),flush=True)
            continue
        chosen=[]
        while cand and len(chosen)<limit:
            # Center of accepted range, then farthest point, earlier in a tie.
            if not chosen:i=cand[len(cand)//2]
            else:i=max(cand,key=lambda j:min(abs(j-x) for x in chosen))
            chosen.append(i)
            cand=[j for j in cand if abs(j-i)>=9]
        for rank,anchor in enumerate(chosen,1):
            suffix=f'{a}_{s.replace("/","_")}_{anchor:04d}'
            for j in range(9):
                i=anchor+j-4
                ref=tr.optical(a,pos[i],q[i])
                out.append(dict(air=a,seq=s,idx=i,file=files[i],rank=rank,episode=suffix,anchor=anchor,frame=j,file_no=ts[i],
                    t=v['t'][i]-v['t'][anchor-4],ref_x=ref[0],ref_y=ref[1],ref_z=ref[2],ref_u=uv[i,0,0],ref_v=uv[i,0,1],
                    **dict(zip(['tx','ty','tz','qx','qy','qz','qw'],[*v['pos'][i],*v['quat'][i]])),
                    x_min=uv[i,1:,0].min(),x_max=uv[i,1:,0].max(),y_min=uv[i,1:,1].min(),y_max=uv[i,1:,1].max()))
    d=pd.DataFrame(out).sort_values(['rank','air','seq','frame']).reset_index(drop=True)
    assert not d.duplicated(['air','seq','idx']).any()
    PRIVATE.mkdir(exist_ok=True,parents=True)
    audit=pd.DataFrame(logs)
    selected=set(zip(d.air,d.seq,d.anchor))
    audit['selected']=[int((a,s,i) in selected) for a,s,i in zip(audit.air,audit.seq,audit.idx)]
    audit.to_csv(PRIVATE/'selection.csv',index=False)
    print('anchors',audit.status.value_counts().to_dict(),'selected by rank',d.groupby('rank').episode.nunique().to_dict(),'flights',d.groupby(['air','seq']).ngroups,flush=True)
    d.to_csv(PRIVATE/'plan.csv',index=False)
    return d
def load(row,fetch):
    out=row.copy()
    for p,rel in paths(row):
        if not p.exists() and fetch:
            for retry in range(7):
                try:
                    if not hasattr(LOCAL,'ses'):LOCAL.ses,LOCAL.url=get_session()
                    r=LOCAL.ses.get(LOCAL.url+rel.as_posix(),timeout=32)
                    r.raise_for_status()
                    b=r.content
                    if rel.suffix=='.jpg':assert cv2.imdecode(np.frombuffer(b,np.uint8),1).shape==(1080,1920,3)
                    else:assert len(list(map(float,b.split())))==16
                    p.parent.mkdir(exist_ok=True,parents=True)
                    tmp=p.with_suffix('.tmp')
                    tmp.write_bytes(b)
                    tmp.replace(p)
                    break
                except Exception as exc:
                    if hasattr(LOCAL,'ses'):
                        LOCAL.ses.close();del LOCAL.ses
                    print('retry',retry,rel,type(exc).__name__,flush=True)
                    if retry==6:raise
                    time.sleep(min(20,2**retry))
        b=p.read_bytes()
        if rel.suffix=='.jpg':
            out['sha256']=sha(b)
        else:
            vals=b.split()
            assert len(vals)==16
            out['label_sha']=sha(b)
            out['label_dt']=int(vals[0])-int(vals[8])
            out['stamp']=int(vals[8])
            out['pose_diff']=max(abs(float(x)-row[k]) for x,k in zip(vals[9:],['tx','ty','tz','qx','qy','qz','qw']))
            assert out['pose_diff']<1.e-10
    return out
def run(opts):
    d=select(opts.limit)
    if opts.plan:return
    rows=[];t0=time.time()
    with ThreadPoolExecutor(opts.workers) as pool:
        for rank,g in d.groupby('rank'):
            todo=[pool.submit(load,row,opts.fetch) for row in g.to_dict('records')]
            for f in as_completed(todo):
                rows.append(f.result())
                if len(rows)%50==0:print('verified',len(rows),'of',len(d),'after',int(time.time()-t0),'s',flush=True)
            p=pd.DataFrame(rows).sort_values(['rank','air','seq','frame'])
            assert len(p)==p.sha256.nunique()
            np.testing.assert_allclose(p.t,(p.stamp-p.groupby('episode').stamp.transform('first'))*1.e-9,atol=1.e-12)
            assert set(p.sha256).isdisjoint(pd.read_csv(ROOT/'gate/mav/donors.csv').sha256)
            p.to_csv(PRIVATE/'manifest.csv',index=False)
            print('rank',rank,'done',len(p),'images',flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--limit',type=int,default=3)
    ap.add_argument('--fetch',action='store_true')
    ap.add_argument('--plan',action='store_true')
    ap.add_argument('--workers',type=int,default=6)
    run(ap.parse_args())

