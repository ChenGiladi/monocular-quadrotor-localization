"""Separate calibration scenes for simultaneous center-error radii."""
import json,sys,hashlib,math
from pathlib import Path
import numpy as np
from geometry import observer
from depth import HERE,data,red_drone_mask
def collect_cal():
    import collect as sim
    seed0=950000
    sim.SPLITS['cal']=(seed0,48)
    f=HERE/'data/cal';f.mkdir(exist_ok=True)
    rng=np.random.default_rng(584119)
    rec={}
    for j,k in enumerate(rng.integers(0,4,48)):
        k=int(k)
        path=f/f'{sim.FAMILIES[k]}_{j:02d}.npz'
        if not path.exists():np.savez_compressed(path,**sim.run('cal',k,j))
        with np.load(path) as d:
            rec[path.name]=[int(d['seed']),len(d['rgb']),hashlib.sha256(path.read_bytes()).hexdigest()]
        if j%8==7:print('cal',j+1,flush=True)
    (f/'index.json').write_text(json.dumps(dict(version=sim.mujoco.__version__,source=hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),records=rec),indent=1))
def scale(xyz,clip):
    # 1 px range perturbation in a 44 cm facing width, with a 1 cm floor
    z=xyz[2]
    return (.01+max(z-.22,0.)**2/(.44*103.92304845413264))*(2. if clip else 1.)
def calibrate():
    from evaluation import truths
    res=[]
    for s,i,im,K in data('cal'):
        m=red_drone_mask(im)
        if not m.any():continue
        clipped=bool(m[[0,-1]].any() or m[:,[0,-1]].any())
        res.append(dict(key=f'{s}.{i}',scene=s,clip=clipped,xyz={'support':observer.support_only(im,K).tolist()}))
    t=truths('cal')
    for v in res:v['errors']={'support':float(np.linalg.norm(t[v['key']]-v['xyz']['support']))}
    return res
def apply(out=HERE/'results'):
    cal=calibrate()
    (out/'cal_rows.json').write_text(json.dumps(cal,allow_nan=False,indent=1))
    obs=sorted(set(v['scene'] for v in cal))
    n=len(obs)
    rank=math.ceil(.90*(n+1))
    result={'n':n,'rank':rank}
    for method in ('fixed','scaled'):
        def denom(v):return 1. if method=='fixed' else scale(v['xyz']['support'],v['clip'])
        def score(v):return v['errors']['support']/denom(v)
        def maxima(rows):return [max(score(v) for v in rows if v['scene']==s) for s in sorted(set(v['scene'] for v in rows))]
        q=sorted(maxima(cal))[rank-1]
        r={'q':q}
        for split in ['test','scale','yaw']:
            rr=json.loads((out/(split+'_rows.json')).read_text())
            mm=maxima(rr)
            a=[q*denom(v) for v in rr]
            r[split]=dict(n=len(mm),covered=sum(v<=q for v in mm),fraction=float(np.mean(np.array(mm)<=q)),
                       frame_coverage=float(np.mean([score(v)<=q for v in rr])),median_m=float(np.median(a)),p90_m=float(np.quantile(a,.9)),mean_m=float(np.mean(a)))
        result[method]=r
    print(result)
    (out/'radii.json').write_text(json.dumps(result,indent=1,allow_nan=False))
if __name__=='__main__':
    if 'collect' in sys.argv:collect_cal()
    if 'score' in sys.argv:apply()
