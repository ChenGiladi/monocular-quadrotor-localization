"""Independent post hoc diagnostics from frozen arrays. Run with py -3 -B."""
import sys
from pathlib import Path
import json
from collections import Counter
import numpy as np

base = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(base))
from geometry.observer import _component, _bright, shadow_mask

def border(mask):
    return bool(mask[[0,-1]].any() or mask[:, [0,-1]].any())

def extent(n):
    # Exact support for the nominal, world-aligned body and both arms.
    u = abs(n)
    body = .22 * (u[0] + u[1]) + .07 * u[2]
    arm = .28 * max(u[0], u[1]) + .025 * np.linalg.norm(n)
    return max(body, arm)

def main():
    read = lambda name: json.loads((base/'results'/name).read_text())
    rows = read('test_rows.json')
    quant = read('radii.json')['scaled']['q']
    # Optical right, down and forward correspond to -Y, -Z and +X in the world.
    aligned = np.array([[0,0,1],[-1,0,0],[0,-1,0]])
    records = []
    current = None
    for r in rows:
        scene, idx = r['key'].split('.')
        i = int(idx)
        if scene != current:
            current = scene
            with np.load(base/'data/test'/(scene + '.npz')) as ar:
                assert ar['angle'] == 0 and ar['scale'] == 1
                images, poses, K = ar['rgb'], ar['pose'], ar['K']
        rgb, world_opt = images[i], poses[i,:3,:3]
        deviation = np.degrees(np.arccos(np.clip((np.trace(aligned.T @ world_opt)-1)/2,-1.,1.)))
        p, est = np.array(r['gt']), np.array(r['xyz']['support'])
        # Exact checks against the optical plane and four image-side halfspaces.
        crosses = p[2] <= extent(world_opt[:,2])
        outside = False
        for j, size in ((0,rgb.shape[1]),(1,rgb.shape[0])):
            for sign, pixel in ((-1,-.5),(1,size-.5)):
                q = (pixel-K[j,2])/K[j,j]
                n = np.eye(3)[j] - q*np.eye(3)[2]
                if sign*np.dot(p,n) + extent(world_opt @ n) > 0:
                    outside = True
        # Replicate the branch conditions before fitting the edge equations.
        bright, recovered = _component(_bright(rgb)), shadow_mask(rgb)
        assert border(bright) == r['clip']
        h = recovered.sum(0)
        high = np.percentile(h[h>0],90)
        count = (_bright(rgb) & recovered).sum(0)
        front = count >= .56*np.maximum(h,high)
        u = np.flatnonzero(h)
        body = np.flatnonzero(h >= .56*high)
        if np.mean(np.nonzero(recovered)[1]) < K[0,2]:
            body = recovered.shape[1] - 1 - body[::-1]
        span = u[-1] - u[0] + 1
        strip = span > .65*rgb.shape[1] and span > 4.5*np.median(h[u])*K[0,0]/K[1,1]
        branch = 'arm' if strip else 'front' if front.any() else 'side' if body[0] > K[0,2]+1 else 'other'
        radius = quant*(.01+max(est[2]-.22,0)**2/(.44*K[0,0]))*(1+border(bright))
        e = np.linalg.norm(p-est)
        assert abs(e-r['errors']['support']) < 1e-12
        records.append(dict(key=r['key'],scene=scene,z=p[2],zhat=est[2],err=e,
            angular_deviation=deviation,
            bright=border(bright),recovered=border(recovered),outside=outside,crosses=bool(crosses),
            branch=branch,miss=bool(e>radius)))
    errors = {r['key']:r['errors'] for r in rows}
    def describe(subset):
        scenes = sorted(set(v['scene'] for v in subset))
        groups = [[errors[v['key']] for v in subset if v['scene']==s] for s in scenes]
        means = {method:float(np.mean([np.mean([e[method] for e in byscene]) for byscene in groups]))
                  for method in ('support','face_width','box_censored','shadow_height','shadow_tree','depth')} if groups else {}
        return dict(n=len(subset),scenes=len(set(v['scene'] for v in subset)),
            misses=sum(v['miss'] for v in subset),
            miss_scenes=len(set(v['scene'] for v in subset if v['miss'])),
            branches=dict(Counter(v['branch'] for v in subset)),
            border_bright=sum(v['bright'] for v in subset),
            border_recovered=sum(v['recovered'] for v in subset),
            outside_frustum=sum(v['outside'] for v in subset),
            crosses_optical_plane=sum(v['crosses'] for v in subset),
            conditional_scene_means_m=means,
            median_error=float(np.median([v['err'] for v in subset])) if subset else None)
    groups = dict(all=records,scaled_miss=[v for v in records if v['miss']],
       no_bright_touch=[v for v in records if not v['bright']],
       near=[v for v in records if v['z']<.60],far=[v for v in records if v['z']>=.60],
       behind=[v for v in records if v['crosses']],small_prediction=[v for v in records if v['zhat']<=.22],
       some_extent_outside_image_pyramid=[v for v in records if v['outside']],
       entirely_forward=[v for v in records if not v['crosses']],
       whole_object_in_image_pyramid=[v for v in records if not v['outside']])
    for name in ('front','side','arm','other'):
        groups[name] = [v for v in records if v['branch']==name]
    result = {k:describe(v) for k,v in groups.items()}
    result['SO3_deviation_deg_min_median_p95_max']=np.quantile([v['angular_deviation'] for v in records],[0,.5,.95,1]).tolist()
    result['largest_errors']=sorted(records,key=lambda v:-v['err'])[:8]
    txt=json.dumps(result,indent=2,allow_nan=False)
    Path(__file__).with_name('diagnostics.json').write_text(txt,encoding='utf8')
    print(txt)
if __name__=='__main__':
    main()
