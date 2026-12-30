"""Features and independent same-pixel retention labels for the prior R03_D1 masks."""
from pathlib import Path
import csv
import gzip
import io
import sys

import numpy as np

BASE = Path(__file__).resolve().parent
OUT = BASE.parents[1]/'dpj/outputs'
sys.path.insert(0, str(BASE.parent))
from contour import describe, lost

LEVELS = [1., .75, .5, .25]
# Same key order as pixel_check.FRAC. The sign denotes the side removed.
TAGS = [(1.,'both',0)] + [(f,k,s) for f in LEVELS[1:] for k,s in [('right',-1),('left',1)]]


def table(path):
    with path.open(encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def records(cam, q95):
    with np.load(BASE/'internal'/(cam+'.npz'),allow_pickle=False) as data:
        index,depths,bits = data['index'], data['depth'], data['bits']
    for row,z in zip(index,depths,strict=True):
        i,key,x,y,h,w,offset,size,paired = map(int,row)
        f,keep,side = TAGS[key]
        mask = np.unpackbits(bits[offset:offset+size],count=h*w).reshape(h,w)
        features = describe(mask,side)
        if f==1.:
            full,ox,oy,source = mask,x,y,i
        assert i==source
        labels = lost(full,ox,oy,mask,x,y)
        k = (full.shape[0]+19)//20
        # Missing reference support has no known endpoint to test.
        if not full[:k].any():
            labels['top'] = labels['either'] = None
        if not full[-k:].any():
            labels['bottom'] = labels['either'] = None
        if f==1.:
            assert all(t in (None,0) for t in labels.values())
        yield dict(camera=cam,idx=i,fraction=f,keep=keep,paired=paired,
                   depth=z,flag=int(z>q95),**features,**labels)


def coverage(rows,reference):
    stats = []
    for ref in reference:
        cam,f = ref['camera'],float(ref['fraction'])
        relevant = [r for r in rows if r['fraction']==f and cam in ('pooled',r['camera'])]
        pairs = [r for r in relevant if r['paired']]
        valid = [r for r in pairs if r['either'] is not None]
        target = int(ref['eligible_camera_frames'])
        n = 1 if f==1 else 2
        assert len(pairs)==n*int(ref['paired_camera_frames'])==int(ref['directional_observations'])
        assert sum(r['flag'] for r in pairs)==int(ref['flags'])
        assert len(valid)%n==0
        item = dict(camera=cam, fraction=f, eligible_frames=target, planned=n*target,
                    detected=len(relevant), missed=n*target-len(relevant),
                    unpaired_detected=len(relevant)-len(pairs), paired_frames=len(pairs)//n,
                    missing_top=sum(r['top'] is None for r in pairs)//n,
                    missing_bottom=sum(r['bottom'] is None for r in pairs)//n,
                    labeled_frames=len(valid)//n, labeled_estimates=len(valid))
        if cam=='pooled':
            print(item)
        stats.append(item)
    return stats


def write(handle,rows):
    w = csv.DictWriter(handle,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)


if __name__=='__main__':
    q95 = {r['camera']:float(r['Z_p95_m']) for r in table(OUT/'posthoc_train.csv')}
    rows = [row for cam,q in sorted(q95.items()) for row in records(cam,q)]
    assert len({(r['camera'],r['idx'],r['fraction'],r['keep']) for r in rows})==len(rows)
    stats = coverage(rows,table(OUT/'policy.csv'))
    assert len(stats)==20
    with (BASE/'coverage.csv').open('w',encoding='utf-8',newline='') as handle:
        write(handle,stats)
    with (BASE/'features.csv.gz').open('wb') as raw:
        with gzip.GzipFile(fileobj=raw,filename='',mode='wb',mtime=0,compresslevel=6) as z:
            with io.TextIOWrapper(z,encoding='utf-8',newline='') as handle:
                write(handle,rows)
    print('Verified 20 groups. Detected rows',len(rows))

