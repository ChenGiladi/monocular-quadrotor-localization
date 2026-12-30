"""Inspect CTU's MAV6D-derived package without extracting third-party code.
Usage: python -B check_sequences.py DATA_AND_RUNS_TAR_GZ RAW_MAV6D_ROOT
The root only needs {phantom4,mavic2}/test.txt for split checks. No images needed.
Dependencies: numpy, scipy, opencv-python-headless. See the accompanying note.
"""
from pathlib import Path
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import tarfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

# WindyLab MAV6D numerical calibration and the box conventions in the
# YOLOv5-6D-Pose evaluation scripts for Phantom 4 and Mavic 2.
A = np.array([[.6685859,-.74342,.01787715,-.3814142759180792],
              [.01558769,-.01002444,-.99982825,1.604836888783723],
              [.74347153,.66874974,.004886,3.035574156448842]])
K = np.array([[1979.4,0.,976.8189],[0.,1979.1,533.9717],[0.,0.,1.]])
D = np.array([-.2306,.1497,-.00089582,-.00086321,-.0522086113480487])
LIMITS = {'phantom4': ((-.18,.16),(-.16,.18),(-.17,.06)),
          'mavic2': ((-.22503,.05875),(-.16151,.17152),(-.10,.02))}
WIDTH, HEIGHT = 1920,1080

def project(air,xyz,quats):
    corners = np.array(list(itertools.product(*LIMITS[air])))
    model = np.vstack((corners.mean(axis=0),corners))
    world = model @ Rotation.from_quat(quats).as_matrix().transpose(0,2,1) + xyz[:,None,:]
    optical = world @ A[:,:3].T + A[:,3]
    if not np.all(optical[:,:,2] > 0):
        raise ValueError('Invalid optical depth')
    uv = cv2.projectPoints(optical.reshape(-1,3),np.zeros(3),np.zeros(3),K,D)[0]
    return uv.reshape(-1,9,2)

def main():
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument('archive',type=Path)
    opts.add_argument('mav6d',type=Path)
    opts.add_argument('--out',type=Path,default=Path('outputs'))
    a=opts.parse_args()
    if hashlib.sha256(a.archive.read_bytes()).hexdigest() != 'bb36790115c48ca0622d703b196ce739c562865f1ab61836add67c3fd74e0006':
        raise ValueError('Unexpected CTU package revision. Check split identities before comparing.')
    records=[]
    with tarfile.open(a.archive,mode='r:gz') as pack:
        for air in LIMITS:
            lines=(a.mav6d/air/'test.txt').read_text(encoding='utf-8-sig').splitlines()
            listing=[s.strip().replace('\\','/') for s in lines if s.strip()]
            if len(listing)!=len(set(listing)): raise ValueError('Duplicate raw image')
            named=Counter('/'.join(s.split('/')[-3:-1]) for s in listing)
            seen=set()
            for split in ('train','test'):
                part=json.load(pack.extractfile(f'data/{air}_{split}/{split}.json'))
                for v in part.values():
                    key=v['orig_session']+'/'+v['orig_sequence']
                    if key in seen: raise ValueError(f'Repeated sequence {air}/{key}')
                    seen.add(key)
                    p=np.array(v['pos'],float)
                    q=np.array(v['quat'],float)
                    b=np.array(v['pnp_pos'],float)
                    n=len(v['t'])
                    if (p.shape!=(n,3) or q.shape!=(n,4) or b.shape!=(n,3)
                            or not np.isfinite(p).all() or not np.isfinite(q).all()):
                        raise ValueError('Malformed array')
                    uv=project(air,p,q)
                    outside=((uv<0)|(uv>=[WIDTH,HEIGHT])).any(axis=2)
                    edge=outside[:,1:].any(axis=1)
                    c=uv[:,1:,0]
                    marginal=(c.min(axis=1)<0)|(c.max(axis=1)>=WIDTH)
                    if key in named and named[key]!=n: raise ValueError(f'Length mismatch {air}/{key}')
                    records.append(dict(aircraft=air,session_sequence=key,ctu_split=split,
                        original_test=int(key in named),frames=n,finite_pnp=int(np.isfinite(b).all(axis=1).sum()),
                        box_crosses=int(edge.sum()),left_or_right=int(marginal.sum()),
                        center_outside=int(outside[:,0].sum()),
                        eligible_for_controlled_crops=int((~edge).sum())))
            if not set(named)<=seen: raise ValueError('Raw test sequence absent')
    a.out.mkdir(exist_ok=True,parents=True)
    with (a.out/'sequence_inventory.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    summary={}
    for name,mask in [
            ('all',lambda r:True), ('ctu_train',lambda r:r['ctu_split']=='train'),
            ('ctu_test',lambda r:r['ctu_split']=='test'),
            ('original_test',lambda r:r['original_test']),
            ('both_test',lambda r:r['ctu_split']=='test' and r['original_test']),
            ('original_test_in_ctu_train',lambda r:r['ctu_split']=='train' and r['original_test']),
            ('phantom4_original_test',lambda r:r['aircraft']=='phantom4' and r['original_test']),
            ('mavic2_original_test',lambda r:r['aircraft']=='mavic2' and r['original_test'])]:
        rows=[r for r in records if mask(r)]
        stats={k:sum(r[k] for r in rows) for k in list(records[0])[4:]}
        summary[name]=dict(sequences=len(rows),sequences_with_crossings=sum(r['box_crosses']>0 for r in rows),**stats)
    print(json.dumps(summary,indent=2))
    (a.out/'counts.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    main()
