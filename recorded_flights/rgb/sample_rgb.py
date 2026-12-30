"""Select a bounded, deterministic sample of public MAV6D RGB and matching labels.
Run from this directory, Python 3.11+, OpenCV, NumPy, SciPy, requests.
Run offline without --fetch after local retrieval. Inputs remain private.
"""
import argparse,csv,hashlib,io,json,sys,tarfile,time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
RAW=ROOT/'inputs/mav6d'
CTU=ROOT/'inputs'
sys.path.insert(0,str(CTU))
from check_sequences import project
DATA=DIR/'internal/raw'
def sha(x):
    return hashlib.sha256(x).hexdigest()
def mid(n,m):
    return ((2*np.arange(m)+1)*n // (2*m)).tolist()
def sample():
    archive=CTU/'internal/data_and_runs.tar.gz'
    assert sha(archive.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    with tarfile.open(archive,'r:gz') as f:
        for air,digest in [('phantom4','591ed6e2ba583a25b9c7be22ee18520c9151683579f964933893c4ddfb9cd311'),('mavic2','c41847067c4cb882fc0b6835aab43500884206c6f454718eac4deb8a11d27601')]:
            test=RAW/air/'test.txt'
            assert sha(test.read_bytes())==digest
            names=[l.strip().split('JPEGImages/')[-1] for l in test.read_text().splitlines() if l.strip()]
            part=json.load(f.extractfile(f'data/{air}_test/test.json'))
            for v in part.values():
                seq=v['orig_session']+'/'+v['orig_sequence']
                images=[name for name in names if name.startswith(seq+'/')]
                if not images:continue
                n=len(images)
                assert n==len(v['t']) and images==sorted(images,key=lambda p:int(Path(p).stem))
                points=project(air,np.array(v['pos']),np.array(v['quat']))
                edge=((points[:,1:]<0)|(points[:,1:]>=[1920,1080])).any(axis=(1,2))
                standard=mid(n,8)
                extra=sorted(set(np.where(edge)[0].tolist())-set(standard))
                additions=[extra[j] for j in mid(len(extra),min(4,len(extra)))] if extra else []
                for i in standard+additions:
                    yield dict(air=air,seq=seq,idx=i,file=images[i],sample='uniform' if i in standard else 'extra',cross=int(edge[i])),v['pos'][i]+v['quat'][i],points[i]

class _LocalResponse:
    def __init__(self, path):
        self.content = path.read_bytes()
    def raise_for_status(self):
        pass

class _LocalInputs:
    def __init__(self):
        import os
        self.base = Path(os.environ.get('MAV6D_ROOT', ROOT/'inputs'/'MAV6D_source')).resolve(strict=True)

    def get(self, relative, timeout=None):
        path = (self.base / relative).resolve(strict=True)
        rel = path.relative_to(self.base)
        if len(rel.parts) < 2 or rel.parts[0] not in ('mavic2', 'phantom4'):
            raise ValueError('Unexpected MAV6D source path')
        return _LocalResponse(path)

    def close(self):
        pass

def get_session():
    return _LocalInputs(), ''

def run(batch,fetch):
    sess=None
    out=[]
    for spec,state,uv in batch:
        record=dict(spec)
        for folder,expected in [('JPEGImages',None),('labels',16),('labels_yolo6d',21)]:
            rel=Path(spec['air'])/folder/spec['file']
            if expected:rel=rel.with_suffix('.txt')
            assert not rel.is_absolute() and '..' not in rel.parts
            path=DATA/rel
            if not path.is_file() and fetch:
                for retry in range(4):
                    try:
                        if not sess:sess,url=get_session()
                        r=sess.get(url+rel.as_posix(),timeout=25)
                        r.raise_for_status()
                        b=r.content
                        if expected:assert np.loadtxt(io.BytesIO(b)).shape==(expected,)
                        else:assert cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR).shape==(1080,1920,3)
                        path.parent.mkdir(parents=True,exist_ok=True)
                        path.write_bytes(b)
                        break
                    except Exception as e:
                        print('retry',rel,retry,type(e).__name__,flush=True)
                        if retry==3:raise
                        if sess:sess.close()
                        sess=None
                        time.sleep(2**(retry+1))
            if not path.is_file():raise FileNotFoundError(path)
            b=path.read_bytes()
            record[folder+'_sha256']=sha(b)
            if expected==16:
                pose=np.loadtxt(io.BytesIO(b))
                record['pose_max_abs']=np.abs(pose[9:16]-state).max()
                record['timestamp_agree']=int(b.split()[0]==b.split()[8])
            if expected==21:
                raw=np.loadtxt(io.BytesIO(b))[1:19].reshape(-1,2)*[1920,1080]
                record['projection_max_px']=np.linalg.norm(raw-uv,axis=1).max()
        out.append(record)
        print(record['air'],record['file'],record['sample'],record['cross'],round(record['projection_max_px'],4),flush=True)
    if sess:sess.close()
    return out
def dump(rows,file):
    with Path(file).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fetch',action='store_true')
    opts=p.parse_args()
    items=list(sample())
    print('planned',Counter((a['sample'],a['cross']) for a,b,c in items),flush=True)
    dump([a for a,b,c in items],DIR/'planned.csv')
    count=4
    with ThreadPoolExecutor(count) as ex:
        output=list(ex.map(lambda chunk:run(chunk,opts.fetch),[items[j::count] for j in range(count)]))
    rows=sorted(sum(output,[]),key=lambda x:(x['air'],x['seq'],x['idx']))
    dump(rows,DIR/'manifest.csv')
    assert all(r['pose_max_abs']<1e-5 and r['projection_max_px']<.1 for r in rows)
    print('verified',len(rows))
