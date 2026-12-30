"""Post-hoc comparison of axial-depth rules, with the estimated edge ray held fixed."""
import csv,json
import numpy as np
import pixel_check as px
from pixel_check import d
ref=json.loads((d.OUT/'pixel_audit.json').read_text())
W,H=ref['W'],ref['H']
train,_=d.extract('R02_D1')
cams,_=d.extract('R03_D1')
# Fit once from the calibration flight only. No held-out data enter the limits.
training={cam:np.percentile(P[:,2],[5,50,95],method='linear') for cam,K,D,B,P in train}
with (d.OUT/'posthoc_train.csv').open('w',newline='') as fh:
    w=csv.writer(fh)
    w.writerow(['camera','calibration_frames','Z_p05_m','Z_median_m','Z_p95_m'])
    for cam,K,D,B,P in train:w.writerow([cam,len(P),*training[cam]])
obs={f:{} for f in (1.,.75,.5,.25)}
for c in cams:
    cam,K,D,n,res=px.video('R03_D1',c)
    low,mid,high=training[cam]
    full=res[1.,'none']
    for f in obs:
        sides=['none'] if f==1 else ['left','right']
        ids=full[:,0]
        for s in sides:ids=np.intersect1d(ids,res[f,s][:,0])
        base=full[np.isin(full[:,0],ids)]
        assert np.array_equal(base[:,0],ids)
        p=base[:,5:]
        scores=[]
        for side in sides:
            sub=res[f,side]
            sub=sub[np.isin(sub[:,0],ids)]
            assert np.array_equal(sub[:,0],ids)
            pred=d.predict(K,D,sub[:,1:5],W,H,side)['height_intact_edge']
            z=pred[:,2]
            ray=pred/z[:,None]
            # Keep the same normalized ray for every depth rule.
            choices=[np.full_like(z,mid), np.clip(z,low,high), z, K[0,0]*H/base[:,4]]
            scores.append(np.column_stack([100*np.linalg.norm(p-ray*q[:,None],axis=1) for q in choices]))
        obs[f][cam]=np.mean(scores,axis=0)
assert all(ref['sha256'][k]==v for k,v in d.FILES.items())
checks={float(r['fraction']):r for r in csv.DictReader((d.OUT/'height_check.csv').open())}
with (d.OUT/'posthoc.csv').open('w',newline='') as fh:
    w=csv.writer(fh)
    w.writerow(['fraction','camera','n_camera_frames','median_train_Z_error_cm','clipped_height_Z_error_cm','height_Z_error_cm','intact_depth_cut_ray_error_cm'])
    for f,by_cam in obs.items():
        pooled=np.vstack(list(by_cam.values()))
        if f<1:
            r=checks[f]
            assert len(pooled)==int(r['paired_camera_frames'])
            np.testing.assert_allclose(pooled.mean(0)[2:],[float(r['cut_error_cm']),float(r['full_depth_cut_ray_error_cm'])],rtol=0,atol=1e-7)
        for cam,values in by_cam.items():w.writerow([f,cam,len(values),*values.mean(0).tolist()])
        row=[f,'pooled',len(pooled),*pooled.mean(0).tolist()]
        w.writerow(row)
        print(row,flush=True)
