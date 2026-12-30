"""Verify the exported labels and coverage without calling the label function."""
from pathlib import Path
import csv
import gzip
from collections import Counter

import numpy as np

BASE = Path(__file__).resolve().parent


def records(cam):
    with np.load(BASE/'internal'/(cam+'.npz'),allow_pickle=False) as z:
        index,bits = z['index'],z['bits']
    for i,key,x,y,h,w,offset,size,_ in index:
        mask = np.unpackbits(bits[offset:offset+size])[:h*w].reshape(h,w)
        if key==0:
            v,u = np.where(mask)
            ref_idx = i
            width = int(np.ceil(h*.05))
            bands = [(u[region]+x,v[region]+y) for region in (v<width,v>=h-width)]
        assert ref_idx==i
        labels = []
        for X,Y in bands:
            if len(X):
                inside = (X>=x)&(X<x+w)&(Y>=y)&(Y<y+h)
                survived = mask[Y[inside]-y,X[inside]-x].any()
                labels.append(str(int(not survived)))
            else:
                labels.append('')
        labels.append('' if '' in labels else max(labels))
        yield i,key,labels


def run():
    summary = Counter()
    with gzip.open(BASE/'features.csv.gz','rt',encoding='utf-8',newline='') as fh:
        rd = csv.DictReader(fh)
        for p in sorted((BASE/'internal').glob('*.npz')):
            for i,key,labels in records(p.stem):
                r = next(rd)
                assert r['camera']==p.stem and int(r['idx'])==i
                f = [1.,.75,.75,.5,.5,.25,.25][key]
                side = 'both' if key==0 else ('right' if key%2==1 else 'left')
                assert float(r['fraction'])==f and r['keep']==side
                assert [r[k] for k in ('top','bottom','either')]==labels
                if int(r['paired']) and r['either']!='':
                    summary[p.stem,f]+=1
                    summary['pooled',f]+=1
        assert next(rd,None) is None
    with (BASE/'coverage.csv').open() as fh:
        for r in csv.DictReader(fh):
            assert summary[r['camera'],float(r['fraction'])]==int(r['labeled_estimates'])
    print('All registered-pixel labels and labeled coverage verified.')


if __name__=='__main__':
    run()

