"""Unseen sensor frames of the eight common test flights, after excluding all previous image panels."""
from pathlib import Path
import argparse,csv,sys,json,tarfile
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
import select_images as si
import verify_alignment as va
RAW=BASE/'internal/raw'
ARCHIVE=si.CTU/'internal/data_and_runs.tar.gz'
N=20
TEST_HASH={'phantom4':'591ed6e2ba583a25b9c7be22ee18520c9151683579f964933893c4ddfb9cd311',
           'mavic2':'c41847067c4cb882fc0b6835aab43500884206c6f454718eac4deb8a11d27601'}
PANELS=('extended.csv','rgb/manifest.csv','rgb/train_manifest.csv','rgb/calibration_manifest.csv',
        'follow.csv','height/mavfresh/fresh.csv','height/mavfresh/donors.csv','ends/new/manifest.csv')
def exclusions():
    names=set()
    hashes=set()
    for filename in PANELS:
        with (ROOT/filename).open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                names.add((r['air'],r['file']))
                hashes.add(r.get('sha256') or r['JPEGImages_sha256'])
    return names,hashes

def select():
    assert si.sha(ARCHIVE.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    excluded,_=exclusions()
    rows=[]
    with tarfile.open(ARCHIVE) as f:
        for air in ['phantom4','mavic2']:
            assert si.sha((si.RAW/air/'test.txt').read_bytes())==TEST_HASH[air]
            names=[line.strip().split('JPEGImages/')[-1] for line in (si.RAW/air/'test.txt').read_text().splitlines() if line.strip()]
            assert len(names)==len(set(names))
            data=json.load(f.extractfile(f'data/{air}_test/test.json'))
            for v in data.values():
                seq=v['orig_session']+'/'+v['orig_sequence']
                images=[s for s in names if s.startswith(seq+'/')]
                if not images:continue
                assert len(v['t'])==len(images) and images==sorted(images,key=lambda p:int(Path(p).stem))
                remaining=[i for i,name in enumerate(images) if (air,name) not in excluded]
                assert len(remaining)>=N
                chosen=[remaining[i] for i in si.mid(len(remaining),N)]
                uv=si.project(air,np.asarray(v['pos'])[chosen],np.asarray(v['quat'])[chosen])
                crossing=((uv[:,1:]<0)|(uv[:,1:]>=[1920,1080])).any(axis=(1,2))
                print(air,seq,'n',len(images),'available',len(remaining),'selected',len(chosen),flush=True)
                for i,cross in zip(chosen,crossing):
                    rows.append(dict(air=air,seq=seq,idx=i,file=images[i],uniform=1,cross=int(cross),
                                     reference=v['pos'][i]+v['quat'][i]))
    assert len(rows)==8*N
    return rows

def verify(rows):
    pairs=Counter((r['air'],r['seq']) for r in rows)
    assert len(pairs)==8 and set(pairs.values())=={N}
    names,hashes=exclusions()
    assert len({(r['air'],r['file']) for r in rows})==8*N
    assert len({r['sha256'] for r in rows})==8*N
    assert not any((r['air'],r['file']) in names or r['sha256'] in hashes for r in rows)
    assert not any(r['seq'] in ('01/0110','01/0116') for r in rows)
    print('Disjoint image filenames and hashes, previously studied flights.',flush=True)

def obtain(rows,fetch):
    si.DATA=va.DATA=RAW
    def task(k):
        a=rows[k::4]
        si.batch(a,fetch)
        va.check(a,fetch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(task,range(4)))
    assert max(r['max_abs'] for r in rows)<1e-6
    verify(rows)
    identity='\n'.join(','.join(r[k] for k in ('air','file','sha256','label_sha')) for r in rows)
    assert si.sha(identity.encode())=='7081e523849135072c5d472c5a0c514fdafc7813dc82c92c40fb52dd09c3f8fc'
    print('Label check',len(rows),'max abs',max(r['max_abs'] for r in rows),
          'timing mismatches',sum(r['dt_labels']!=0 for r in rows),flush=True)

def primary(rows):
    keep=('air','seq','idx','file','uniform','cross','sha256')
    return [{k:r[k] for k in keep} for r in rows]

if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--fetch',action='store_true')
    rows=select()
    obtain(rows,arg.parse_args().fetch)
    si.dump(primary(rows),BASE/'manifest.csv')
    si.dump(rows,BASE/'verified.csv')

