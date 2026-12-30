"""Paired sensitivity to measuring apparent height again after a horizontal cut."""
import csv, json
import numpy as np
import pixel_check as px
from pixel_check import d
ref=json.loads((d.OUT/'pixel_audit.json').read_text())
W,H=ref['W'],ref['H']
cams,_=d.extract('R03_D1')
obs={f:[] for f in (.75,.5,.25)}
for c in cams:
    cam,K,D,n,res=px.video('R03_D1',c)
    full=res[1.,'none']
    for f in obs:
        ids=np.intersect1d(np.intersect1d(full[:,0],res[f,'left'][:,0]),res[f,'right'][:,0])
        base=full[np.isin(full[:,0],ids)]
        assert np.array_equal(base[:,0],ids)
        p=base[:,5:]
        ctrl=d.predict(K,D,base[:,1:5],W,H,'none')['height_intact_edge']
        for side in ('left','right'):
            cut=res[f,side]
            sub=cut[np.isin(cut[:,0],ids)]
            assert np.array_equal(sub[:,0],ids)
            pred=d.predict(K,D,sub[:,1:5],W,H,side)['height_intact_edge']
            ratio=sub[:,4]/base[:,4]
            # Diagnostic only: fixed measured bearing and pre-cut box depth on the same reference.
            replay=pred*ratio[:,None]
            def err(q):return 100*np.linalg.norm(p-q,axis=1)
            obs[f].append(np.column_stack([ratio,err(ctrl),err(pred),err(replay)]))
assert all(ref['sha256'][k]==v for k,v in d.FILES.items())
rows=list(csv.DictReader((d.OUT/'pixels.csv').open()))
with (d.OUT/'height_check.csv').open('w',newline='') as fh:
    writer=csv.writer(fh)
    writer.writerow(['fraction','paired_camera_frames','median_height_ratio','percent_below_80pct_height','full_error_cm','cut_error_cm','full_depth_cut_ray_error_cm'])
    for f,data in obs.items():
        a=np.vstack(data)
        row=next(r for r in rows if r['method']=='height_intact_edge' and r['camera']=='pooled' and float(r['retained_fraction'])==f)
        assert abs(float(row['mean_error_cm'])-a[:,2].mean())<1e-7
        output=[f,len(a)//2,float(np.median(a[:,0])),float(100*np.mean(a[:,0]<.8)),*a[:,1:].mean(0).tolist()]
        writer.writerow(output)
        print(output)
