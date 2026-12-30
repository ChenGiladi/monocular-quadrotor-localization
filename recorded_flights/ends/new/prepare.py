"""Select CTU training flights that have not been used by this study.

Run after the earlier image panels. Run with --fetch for first access to
MAV6D originals, then without --fetch for local raw verification.
"""
from pathlib import Path
import argparse, csv, sys, json, tarfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BASE=Path(__file__).resolve().parent
RAW=BASE/'internal/raw'
sys.path.insert(0,str(ROOT))
import select_images as si
import verify_alignment as va
ARCHIVE=si.CTU/'internal/data_and_runs.tar.gz'
N=12

def exclusions():
    files=[ROOT/p for p in ('extended.csv','follow.csv','height/mavfresh/fresh.csv',
                'height/mavfresh/donors.csv','rgb/manifest.csv','rgb/train_manifest.csv',
                'rgb/calibration_manifest.csv')]
    assert all(p.exists() for p in files)
    files=set(files)|set((ROOT/'rgb').glob('*.csv'))|set((ROOT).glob('*.csv'))|set((ROOT/'height/mavfresh').glob('*.csv'))
    flights=set()
    hashes=set()
    for file in sorted(files):
        with file.open(encoding='utf-8-sig') as fp:
            rows=csv.DictReader(fp)
            if not {'air','seq'}.issubset(rows.fieldnames): continue
            for r in rows:
                flights.add((r['air'],r['seq']))
                for k in ['sha256','JPEGImages_sha256']:
                    if r.get(k): hashes.add(r[k])
    assert len(flights)==115
    return flights,hashes

def names(p):
    return {l.strip().split('JPEGImages/')[-1] for l in p.read_text().splitlines() if l.strip()}

def select():
    used,_=exclusions()
    assert si.sha(ARCHIVE.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    rows=[]
    with tarfile.open(ARCHIVE) as a:
        for air in ('mavic2','phantom4'):
            test=names(si.RAW/air/'test.txt')
            train=names(si.DATA/air/'train.txt')
            assert not test & train
            part=json.load(a.extractfile(f'data/{air}_train/train.json'))
            flights={v['orig_session']+'/'+v['orig_sequence']:v for v in part.values()}
            assert len(flights)==len(part)
            for seq,v in sorted(flights.items()):
                if (air,seq) in used: continue
                files=sorted((p for p in test|train if p.startswith(seq+'/')),key=lambda p:int(Path(p).stem))
                assert len(files)==len(v['t']) and len(files)>=N,(air,seq,len(files),len(v['t']))
                split='test' if files[0] in test else 'train'
                assert all((p in test)==(split=='test') for p in files)
                pts=si.project(air,np.array(v['pos']),np.array(v['quat']))
                cross=((pts[:,1:]<0)|(pts[:,1:]>=[1920,1080])).any(axis=(1,2))
                for i in si.mid(len(files),N):
                    rows.append(dict(air=air,seq=seq,idx=i,file=files[i],uniform=1,cross=int(cross[i]),mav_split=split,
                                     reference=v['pos'][i]+v['quat'][i]))
    assert len(rows)==14*N and len({(r['air'],r['file']) for r in rows})==14*N
    assert sum(r['mav_split']=='test' for r in rows)==10*N
    return rows

def verify(rows):
    used,old_hash=exclusions()
    fl=Counter((r['air'],r['seq']) for r in rows)
    assert len(fl)==14 and set(fl.values())=={N} and not set(fl)&used
    hashes={r['sha256'] for r in rows}
    assert len(hashes)==14*N and not hashes&old_hash
    assert max(float(r['max_abs']) for r in rows)==0

def obtain(rows,fetch):
    si.DATA=va.DATA=RAW
    def task(k):
        subset=rows[k::4]
        si.batch(subset,fetch)
        va.check(subset,fetch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(task,range(4)))
    verify(rows)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    opt=parser.parse_args()
    rows=select()
    print('Selected',Counter((r['air'],r['seq'],r['mav_split']) for r in rows),flush=True)
    obtain(rows,opt.fetch)
    si.dump(rows,BASE/'manifest.csv')
    print('Verified',len(rows),'images with raw pose matches. Different timestamps',
          sum(r['dt_labels']!=0 for r in rows),'largest absolute difference',max(abs(r['dt_labels']) for r in rows))

