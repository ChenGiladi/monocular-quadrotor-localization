"""Disjoint adaptation, fresh background and test images using published RGB and pose splits."""
from pathlib import Path
import sys, csv, json, tarfile, argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
RAW=BASE/'internal/raw'
sys.path.insert(0,str(ROOT))
import select_images as si
import verify_alignment as va
import trial
ARCHIVE=si.CTU/'internal/data_and_runs.tar.gz'
PRIOR=['rgb/train_manifest.csv','height/mavfresh/donors.csv','rgb/calibration_manifest.csv','ends/new/manifest.csv',
       'follow.csv','height/mavfresh/fresh.csv','extended.csv','matched/session/manifest.csv','rgb/manifest.csv']
def history():
    old=set();hashes=set();flights=[]
    for filename in PRIOR:
        with (ROOT/filename).open(encoding='utf-8-sig') as f:
            rows=list(csv.DictReader(f))
        flights.append({(r['air'],r['seq']) for r in rows})
        for r in rows:
            old.add((r['air'],r['file']))
            h=r.get('sha256') or r['JPEGImages_sha256']
            assert len(h)==64
            hashes.add(h)
    tests=flights[0]|flights[1]
    donors=flights[2]|{(a,s) for a,s in flights[3] if a=='mavic2' and s[:2] in ['01','02']}
    adapt=flights[4]|flights[5]
    assert len(adapt)==46 and len(tests)==41 and len(donors)==26
    assert not (tests&donors or tests&adapt or donors&adapt)
    assert len(set.union(*flights))==129
    return tests,donors,old,hashes
def mid(xs,n):
    assert len(xs)>=n
    return [xs[(2*i+1)*len(xs)//(2*n)] for i in range(n)]
def select():
    tests,donors,old,hashes=history()
    assert si.sha(ARCHIVE.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    with tarfile.open(ARCHIVE) as f:
        for air in ['mavic2','phantom4']:
            tr=si.DATA/air/'train.txt'
            te=si.RAW/air/'test.txt'
            assert si.sha(tr.read_bytes())=={'phantom4':'2f73d45b6824c35be68ef6a43e2b58c5578bb885cff15c781ecebff227de715a','mavic2':'66088373b8d1b0a53f546527b5b81c2a127774af3178c804657c9c14e9c131e7'}[air]
            assert si.sha(te.read_bytes())=={'phantom4':'591ed6e2ba583a25b9c7be22ee18520c9151683579f964933893c4ddfb9cd311','mavic2':'c41847067c4cb882fc0b6835aab43500884206c6f454718eac4deb8a11d27601'}[air]
            names=lambda p:{k.strip().split('JPEGImages/')[-1] for k in p.read_text().splitlines() if k.strip()}
            train=names(tr);test=names(te)
            assert not train&test
            old.add((air,min(test)))
            data=json.load(f.extractfile(f'data/{air}_train/train.json'))
            for v in data.values():
                seq=v['orig_session']+'/'+v['orig_sequence']
                key=air,seq
                if key not in donors|tests:continue
                files=sorted((k for k in train|test if k.startswith(seq+'/')),key=lambda n:int(Path(n).stem))
                assert len(files)==len(v['t'])
                if key in tests:assert set(files)<=train
                uv=si.project(air,np.asarray(v['pos']),np.asarray(v['quat']))
                edge=((uv[:,1:]<0)|(uv[:,1:]>=[1920,1080])).any(axis=(1,2))
                rest=[i for i,k in enumerate(files) if (air,k) not in old]
                if key in donors:
                    group=sorted(s for a,s in donors if a==air and s[:2]==seq[:2])
                    first=mid(rest,9//len(group)+int(group.index(seq)<9%len(group)))
                    extra=[]
                else:
                    first=mid(rest,12)
                    remain=[i for i in rest if edge[i] and i not in first]
                    extra=mid(remain,min(8,len(remain)))
                for i in first+extra:
                    ref=trial.optical(air,np.asarray(v['pos'][i]),v['quat'][i])
                    pose=v['pos'][i]+v['quat'][i]
                    yield dict(air=air,seq=seq,idx=i,file=files[i],uniform=int(i in first and key in tests),cross=int(edge[i]),donor=int(key in donors),
                        ref_x=ref[0],ref_y=ref[1],ref_z=ref[2],**dict(zip(['tx','ty','tz','qx','qy','qz','qw'],pose)),reference=pose)
def obtain(rows,fetch,n=6):
    si.DATA=va.DATA=RAW
    def worker(k):
        sub=rows[k::n]
        si.batch(sub,fetch)
        va.check(sub,fetch)
    with ThreadPoolExecutor(n) as pool:list(pool.map(worker,range(n)))
    assert all(r['max_abs']==0 for r in rows)
    print('checked',len(rows),flush=True)
def run(fetch):
    rows=list(select())
    donors=[r for r in rows if r['donor']]
    samples=[r for r in rows if not r['donor']]
    assert len(donors)==54 and sum(r['uniform'] for r in samples)==492
    print('samples',len(samples),'donors',len(donors),'crossings',sum(r['cross'] for r in samples),flush=True)
    (BASE/'internal').mkdir(parents=True,exist_ok=True)
    si.dump(rows,BASE/'internal/plan.csv')
    obtain(donors,fetch)
    si.dump(donors,BASE/'donors.csv')
    for a,s in sorted({(r['air'],r['seq'][:2]) for r in donors}):
        arr=np.stack([cv2.imread(str(RAW/a/'JPEGImages'/r['file'])) for r in donors if r['air']==a and r['seq'][:2]==s])
        assert arr.shape==(9,1080,1920,3)
        assert cv2.imwrite(str(BASE/'internal'/f'bg_{a}_{s}.png'),np.partition(arr,4,axis=0)[4])
    for b in range(0,len(samples),108):
        obtain(samples[b:b+108],fetch)
    keys={r['sha256'] for r in rows}
    assert len(keys)==len(rows) and not keys&history()[3]
    si.dump(samples,BASE/'manifest.csv')
    print('done',len(samples))
if __name__=='__main__':
    run('--fetch' in sys.argv)

