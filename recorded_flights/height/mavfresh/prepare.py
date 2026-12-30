"""Construct the additional Mavic 2 evaluation flights. Run with --fetch for first acquisition.
Use original, disjoint background donors. No score computation takes place in this script.
"""
import sys, json, tarfile, argparse, csv
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
import select_images as si
import verify_alignment as va

MODEL='mavic2'
RAW=BASE/'internal/raw'
ARCHIVE=si.CTU/'internal/data_and_runs.tar.gz'

def select():
    assert si.sha(ARCHIVE.read_bytes())=='bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006'
    tr=si.DATA/MODEL/'train.txt'
    te=si.RAW/MODEL/'test.txt'
    assert si.sha(tr.read_bytes())=='66088373b8d1b0a53f546527b5b81c2a127774af3178c804657c9c14e9c131e7'
    assert si.sha(te.read_bytes())=='c41847067c4cb882fc0b6835aab43500884206c6f454718eac4deb8a11d27601'
    def unique(p):
        return {l.strip().split('JPEGImages/')[-1] for l in p.read_text().splitlines() if l.strip()}
    names=unique(tr)
    excluded={str(Path(s).parent.as_posix()) for s in unique(te)}
    assert len(names)==11793
    cases=[]
    with tarfile.open(ARCHIVE) as f:
        for tip in ('train','test'):
            part=json.load(f.extractfile(f'data/{MODEL}_{tip}/{tip}.json'))
            lookup={v['orig_session']+'/'+v['orig_sequence']:v for v in part.values()}
            assert len(lookup)==len(part)
            for session in ('01','02'):
                flights=sorted(key for key in lookup if key.startswith(session+'/') and key not in excluded)
                if tip=='train':flights=flights[:9]
                assert len(flights)=={('train','01'):2,('train','02'):9,('test','01'):5,('test','02'):12}[tip,session]
                for j,key in enumerate(flights):
                    v=lookup[key]
                    files=sorted((s for s in names if s.startswith(key+'/')),key=lambda x:int(Path(x).stem))
                    n=16 if tip=='test' else 9//len(flights)+int(j<9%len(flights))
                    assert len(files)==len(v['t']) and len(files)>=n
                    for i in si.mid(len(files),n):
                        cases.append(dict(air=MODEL,seq=key,idx=i,file=files[i],uniform=int(tip=='test'),
                                          reference=v['pos'][i]+v['quat'][i]))
    assert len(cases)==290 and len({r['file'] for r in cases})==290
    return cases

def disjoint(rows):
    table={r['sha256'] for r in rows}
    seqs={(r['air'],r['seq']) for r in rows}
    assert len(table)==290 and len(seqs)==28
    assert len({r['seq'] for r in rows if r['uniform']})==17
    assert len({r['seq'] for r in rows if not r['uniform']})==11
    for name in ('extended.csv','follow.csv','rgb/train_manifest.csv','rgb/calibration_manifest.csv','rgb/manifest.csv'):
        ref=list(csv.DictReader((ROOT/name).open(encoding='utf-8-sig')))
        assert not seqs & {(r['air'],r['seq']) for r in ref}
        assert not table & {r.get('sha256') or r['JPEGImages_sha256'] for r in ref}
    assert not any(r['seq']=='01/0110' for r in rows)
    assert max(r['max_abs'] for r in rows)==0

def backgrounds(rows):
    for session in ('01','02'):
        imgs=[]
        for r in rows:
            if r['uniform'] or r['seq'][:2]!=session:continue
            raw=(RAW/MODEL/'JPEGImages'/r['file']).read_bytes()
            assert si.sha(raw)==r['sha256']
            im=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
            assert im.shape==(1080,1920,3)
            imgs.append(im)
        assert len(imgs)==9
        bg=np.partition(np.stack(imgs),4,axis=0)[4]
        assert cv2.imwrite(str(BASE/'internal'/f'bg_mavic2_{session}.png'),bg)

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--fetch',action='store_true')
    opt=args.parse_args()
    items=select()
    print('Selected',Counter((r['uniform'],r['seq'][:2]) for r in items),flush=True)
    si.DATA=va.DATA=RAW
    def obtain(k):
        part=items[k::4]
        si.batch(part,opt.fetch)
        va.check(part,opt.fetch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(obtain,range(4)))
    disjoint(items)
    backgrounds(items)
    si.dump([r for r in items if r['uniform']],BASE/'fresh.csv')
    si.dump([r for r in items if not r['uniform']],BASE/'donors.csv')
    print('Checked split, hashes, indexing and sensor poses.',flush=True)
    for group in (0,1):
        sub=[r for r in items if r['uniform']==group]
        print('test' if group else 'donor',len(sub), 'discordant label times',sum(r['dt_labels']!=0 for r in sub),
              'max difference',max(abs(r['dt_labels']) for r in sub),flush=True)

