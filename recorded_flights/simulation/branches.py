"""Audit nominal detections by the branch actually taken. No radii are fitted.
From simulation/ run python -B branches.py ../study (frozen benchmark checkout).
"""
from pathlib import Path
from collections import defaultdict
import sys,csv,json,hashlib
import numpy as np

def run(root,output):
    source=root/'geometry/observer.py'
    digest=hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
    assert digest=='1fd3148fb08ed28829718339257bf67e67f962074b1b95a5242d166bf27c879c'
    sys.path.insert(0,str(root))
    from geometry import observer as ob
    assert Path(ob.__file__).resolve()==source
    # The benchmark file above identifies the implementation of _support.
    # It returns before 'face' is defined on arm-only measurements, with
    # an empty 'face' array on side fallbacks and a nonempty one on front fits.
    branch=[]
    def trace(frame,event,arg):
        if event=='return' and frame.f_code is ob._support.__code__:
            face=frame.f_locals.get('face')
            branch.append('arm' if face is None else ('front' if face.size else 'side'))
    data={r['key']:r for r in json.loads((root/'results/test_rows.json').read_text())}
    radii=json.loads((root/'results/radii.json').read_text())
    q1,q2=[radii[m]['q'] for m in ('fixed','scaled')]
    assert np.allclose([q1,q2],[.41652699007365196,7.346241375059896],rtol=0,atol=1e-14)
    groups=defaultdict(list)
    seen=set()
    for path in sorted((root/'data/test').glob('*.npz')):
        with np.load(path,allow_pickle=False) as z:
            K=z['K']
            for i,(im,true) in enumerate(zip(z['rgb'],z['truth'])):
                bright=ob._component(ob._bright(im))
                key=f'{path.stem}.{i}'
                if not bright.any():
                    assert key not in data
                    continue
                seen.add(key)
                branch.clear()
                prev=sys.getprofile()
                try:
                    sys.setprofile(trace)
                    xyz=ob._support(im,ob.shadow_mask(im),K)
                finally:
                    sys.setprofile(prev)
                assert len(branch)==1
                r=data[key]
                assert r['scene']==path.stem
                err=float(np.linalg.norm(xyz-true))
                np.testing.assert_allclose(xyz,r['xyz']['support'],rtol=0,atol=1e-9)
                np.testing.assert_allclose(err,r['errors']['support'],rtol=0,atol=1e-9)
                contact=bool(bright[[0,-1]].any() or bright[:,[0,-1]].any())
                assert contact==r['clip']
                rs=q2*(1+int(contact))*(.01+max(xyz[2]-.22,0.)**2/(.44*K[0,0]))
                record=(path.stem,100*err,err>q1,err>rs,100*rs)
                groups[branch[0]].append(record)
                groups['all'].append(record)
    assert seen==set(data) and len(seen)==2988
    results=[]
    for name in ('front','arm','side','all'):
        g=groups[name]
        scenes,errs,fixed,scaled,rs=zip(*g)
        def affected(miss):return len({s for s,b in zip(scenes,miss) if b})
        result=dict(branch=name,detections=len(g),scenes=len(set(scenes)),mean_cm=np.mean(errs),
                    median_cm=np.median(errs),p95_cm=np.percentile(errs,95),
                    fixed_misses=sum(fixed),scaled_misses=sum(scaled),
                    scenes_missing_fixed=affected(fixed),scenes_missing_scaled=affected(scaled),
                    scaled_median_radius_cm=np.median(rs))
        results.append(result)
    last=results[-1]
    assert [last[c] for c in ['scenes','fixed_misses','scaled_misses','scenes_missing_fixed','scenes_missing_scaled']]==[125,9,31,8,25]
    with output.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(last))
        w.writeheader()
        w.writerows(results)
    print(output.read_text())

if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),Path(__file__).resolve().with_suffix('.csv'))
