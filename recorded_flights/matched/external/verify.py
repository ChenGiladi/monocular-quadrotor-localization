"""Cross-check all reference positions, image windows, camera projections and source counts."""
import csv
import json
import math
from collections import Counter, defaultdict

import cv2
import ezc3d
import numpy as np

from prepare import BASE, SRC, FRAMES, W, H, IDS


def camera_positions(world, calibration):
    axis=calibration[4:7].copy()
    angle=np.linalg.norm(axis)
    axis/=angle
    # Explicit axis-angle formula, independent of cv2.Rodrigues used in preparation.
    return (world*np.cos(angle)+np.cross(axis,world)*np.sin(angle)
            +np.outer(world@axis,axis)*(1.-np.cos(angle))+calibration[1:4])*.001


def project(p,calibration):
    x,y=(p[:,:2]/p[:,2:]).T
    k1,k2,p1,p2=calibration[10:]
    r=x*x+y*y
    rad=1.+k1*r+k2*r*r
    xy=np.column_stack([x*rad+2*p1*x*y+p2*(r+2*x*x),y*rad+2*p2*x*y+p1*(r+2*y*y)])
    return xy*calibration[7]+calibration[8:10]


def read(name):
    with (BASE/name).open(newline='') as f:
        return list(csv.DictReader(f))


def run():
    sel=read('selection.csv')
    all_rows=read('manifest.csv')
    c3d=ezc3d.c3d(str(SRC/'R01_D2.c3d'))
    traj=c3d['data']['points'][:3]
    ids=np.array(c3d['parameters']['POINT']['LABELS']['value'])
    calib={str(int(v[0])):v for v in np.loadtxt(SRC/'cameras_calibration.csv',delimiter=';',skiprows=1)}
    assert len(sel)==len(set((r['seq'],int(r['idx'])) for r in sel))==len(IDS)*len(calib)==128
    accepted={(r['seq'],int(r['idx'])):r for r in sel if r['status']=='accepted'}
    grouped=defaultdict(list)
    for row in all_rows:
        grouped[row['seq'],int(row['idx'])].append(row)
    assert set(accepted)==set(grouped) and len(all_rows)==7*len(accepted)
    gaps=defaultdict(list)
    withdrawn=Counter()
    for (cam,i),rows in grouped.items():
        assert i in IDS
        r=rows[0]
        v=calib[cam]
        target=['DronV2','Dron1'].index(r['target'])
        world=np.array([traj[:,np.char.startswith(ids,t+':'),i*4].mean(axis=1) for t in ['DronV2','Dron1']])
        p=camera_positions(world,v)
        xy=project(p,v)
        x,y,w,h=[int(r['box_'+name]) for name in 'xywh']
        selected=np.flatnonzero(np.all((xy>=[x,y])&(xy<[x+w,y+h]),axis=1)).tolist()
        assert selected==[target]
        gap=np.linalg.norm(xy[target]-[x+.5*w,y+.5*h])
        assert abs(gap-float(accepted[cam,i]['gap_px']))<1e-8
        gaps[cam].append(gap)
        assert {(float(a['fraction']),a['keep']) for a in rows}=={(1.,'both')}|{(f,s) for f in [.75,.5,.25] for s in ['left','right']}
        for a in rows:
            assert np.max(np.abs(p[target]-[float(a['ref_'+x]) for x in 'xyz']))<1e-10
            assert [float(a[z]) for z in ['fx','fy','cx','cy','d0','d1','d2','d3','d4']]==[v[7],*v[7:],0.]
            lo,hi,x0,y0,x1,y1=[int(a[z]) for z in ['lo','hi','x0','y0','x1','y1']]
            assert (x0,y0,x1,y1)==(max(0,x-24),max(0,y-24),min(W,x+w+24),min(H,y+h+24))
            assert min(x+w,hi)-max(x,lo)==math.ceil(float(a['fraction'])*w)
            assert int(a['side'])==int(hi<x1)-int(lo>x0)
            if int(a['returned']):
                assert lo<=float(a['u'])<hi and y0<=float(a['v'])<y1
                assert 5<=float(a['w'])<=hi-lo and 5<=float(a['h'])<=y1-y0
                side=int(a['side'])
                gap=(hi-1-float(a['u']) if side>0 else float(a['u'])-lo)-(float(a['w'])-1)/2
                if side and gap>5:
                    withdrawn[a['fraction']]+=1
            else:
                assert not any(a[z] for z in ['u','v','w','h','ratio'])
        frame=FRAMES/f'{cam}_{i}.png'
        assert frame.is_file() and frame.stat().st_size>0
    for cam in calib:
        first=min(i for c,i in accepted if c==cam)
        c=cv2.VideoCapture(str(SRC/(cam+'.avi')))
        c.set(cv2.CAP_PROP_POS_FRAMES,first)
        ok,source=c.read()
        c.release()
        assert ok and np.array_equal(cv2.imread(str(FRAMES/f'{cam}_{first}.png')),source)
    summary=dict(selected=len(accepted),status=Counter(a['status'] for a in sel),
                 failure_reasons=Counter(a['reasons'] for a in sel if a['status']!='accepted'),
                 target=Counter(r['target'] for r in accepted.values()),
                 cameras={cam:{'n':len(vals),'median_gap_px':float(np.median(vals))} for cam,vals in gaps.items()},
                 median_gap_px=float(np.median([g for vals in gaps.values() for g in vals])),
                 mask_failures=Counter(r['fraction'] for r in all_rows if r['returned']=='0'),
                 mask_withdrawal_gt_5px=withdrawn,
                 trials=len(all_rows),unique_times=len(set(i for _,i in accepted)))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':run()
