"""Select 32 equispaced records per common test sequence and every box crossing.
Read local MAV6D images, optionally using the public dataset share for missing images.
No ground truth is supplied to the detector. This script chooses records only."""
from pathlib import Path
import sys, csv, io, time, hashlib, json, tarfile, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'rgb'))
from sample_rgb import RAW,CTU,project,get_session,DATA,mid,sha,dump

def index():
    archive=CTU/'internal/data_and_runs.tar.gz'
    assert sha(archive.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    with tarfile.open(archive,'r:gz') as f:
        for air in ['phantom4','mavic2']:
            names=[l.strip().split('JPEGImages/')[-1] for l in (RAW/air/'test.txt').read_text().splitlines() if l.strip()]
            part=json.load(f.extractfile(f'data/{air}_test/test.json'))
            for v in part.values():
                seq=v['orig_session']+'/'+v['orig_sequence']
                images=[name for name in names if name.startswith(seq+'/')]
                if not images: continue
                n=len(images)
                assert n==len(v['t']) and images==sorted(images,key=lambda p:int(Path(p).stem))
                points=project(air,np.array(v['pos']),np.array(v['quat']))
                edge=((points[:,1:]<0)|(points[:,1:]>=[1920,1080])).any(axis=(1,2))
                standard=mid(n,32)
                for i in sorted(set(standard)|set(np.where(edge)[0])):
                    yield dict(air=air,seq=seq,idx=int(i),file=images[i],uniform=int(i in standard),cross=int(edge[i]))

def batch(items,fetch):
    sess=None
    for spec in items:
        rel=Path(spec['air'])/'JPEGImages'/spec['file']
        assert not rel.is_absolute() and '..' not in rel.parts and rel.suffix.lower()=='.jpg'
        path=DATA/rel
        if not path.is_file() and fetch:
            for retry in range(4):
                try:
                    if sess is None:sess,url=get_session()
                    r=sess.get(url+rel.as_posix(),timeout=35)
                    r.raise_for_status()
                    b=r.content
                    assert cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR).shape==(1080,1920,3)
                    path.parent.mkdir(parents=True,exist_ok=True)
                    path.write_bytes(b)
                    break
                except Exception as e:
                    print('retry',rel,retry,type(e).__name__,flush=True)
                    time.sleep(2**retry)
        if not path.is_file(): raise FileNotFoundError(path)
        spec['sha256']=sha(path.read_bytes())
    if sess: sess.close()
    return len(items)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    opts=p.parse_args()
    records=list(index())
    print(len(records),sum(r['uniform'] for r in records),sum(r['cross'] for r in records),flush=True)
    assert sum(r['uniform'] for r in records)==256 and sum(r['cross'] for r in records)==236
    dump(records,HERE/'extended_plan.csv')
    with ThreadPoolExecutor(max_workers=4) as ex:
        print(list(ex.map(lambda i:batch(records[i::4],opts.fetch),range(4))))
    dump(records,HERE/'extended.csv')
