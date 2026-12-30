"""Side-ray range control and oracle direction diagnostics, post hoc.
python -B bearings.py PATH_TO_PUBLIC_REPOSITORY
"""
from pathlib import Path
import sys,json,csv
import numpy as np
from scipy.optimize import minimize_scalar
root=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from geometry.observer import _bright,_component,shadow_mask
def observations(split):
    values=[]
    for file in sorted((root/'data'/split).glob('*.npz')):
        with np.load(file) as d:
            K=d['K']
            for i,(im,p) in enumerate(zip(d['rgb'],d['truth'])):
                bright=_component(_bright(im))
                if not bright.any():continue
                v,u=np.nonzero(bright)
                b=np.linalg.solve(K,[np.median(u),np.median(v),1.])
                y,x=np.nonzero(shadow_mask(im))
                h=.5*(y.max()+y.min())
                a,c=[np.linalg.solve(K,[j,h,1.]) for j in (x.min()-.5,x.max()+.5)]
                # Half angle from the chord of the unit sphere, Eq. 5.
                sine=np.linalg.norm(a/np.linalg.norm(a)-c/np.linalg.norm(c))/2
                direction=(a+c)/np.linalg.norm(a+c)
                assert b@p>0 and direction@p>0, (file.stem,i,p,b,direction)
                assert abs(sine-np.sin(.5*np.arccos((a@c)/(np.linalg.norm(a)*np.linalg.norm(c)))))<1.e-11
                values.append((file.stem,str(i),p,b/np.linalg.norm(b),direction,direction/sine))
    return values

def evaluate(rows,radius=None):
    scenes,ids,gt,bright,box,unit=map(np.asarray,zip(*rows))
    levels,ix,counts=np.unique(scenes,return_inverse=True,return_counts=True)
    def mean(e):return np.mean(np.bincount(ix,weights=e)/counts)
    def error(r):return np.linalg.norm(unit*r-gt,axis=1)
    if radius is None:
        fit=minimize_scalar(lambda r:mean(error(r)),bounds=(0,1),method='bounded',options={'xatol':1.e-10})
        assert fit.success
        return fit.x
    def floor(v):
        return np.linalg.norm(np.cross(gt,v),axis=1)
    data=dict(median_ray=floor(bright),box_ray=floor(box),nominal_sphere=error(.305),fitted_sphere=error(radius))
    with (out/(split+'_bearings.csv')).open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['scene','index']+[k+'_m' for k in data])
        w.writerows(zip(scenes,ids,*data.values()))
    return dict(images=len(ix),observed=len(counts),mean_cm={k:100*mean(v) for k,v in data.items()},
                over_44cm={k:int(np.sum(v>.44)) for k,v in data.items()})

train=observations('train')
radius=evaluate(train)
summary=dict(train_frames=len(train),fitted_radius_m=radius)
for split in ['test','replica']:
    summary[split]=evaluate(observations(split),radius)
print(summary)
(out/'bearings.json').write_text(json.dumps(summary,indent=2)+'\n')
