"""Score the predictions only after trial_images.py terminates."""
import json
import numpy as np
import csv
from trial_images import ROOT, PRED, SPLIT, N, H, W, FRACTIONS, full_ok

def detected(p):
    return p['x']!=''

def get_box(p):
    if not detected(p):
        return None
    return [int(p[k]) for k in ('x','y','w','h')]

def valid(gt):
    x,y=gt
    return (x!=0 or y!=0) and 0<=x<W and 0<=y<H

def close(p,gt):
    return detected(p) and np.hypot(float(p['mid'])+int(p['origin'])-gt[0],float(p['v'])-gt[1])<=24

def stats(rows,truth):
    matched=[r for r in rows if close(r,truth[int(r['frame'])])]
    def errors(items):
        pairs=np.array([[abs(float(r[m])+int(r['origin'])-truth[int(r['frame'])][0]) for m in ('mid','edge')] for r in items])
        if not len(pairs):
            return None
        return dict(n=len(pairs),mae_px=np.mean(pairs,axis=0).tolist(),
                    median_ae_px=np.median(pairs,axis=0).tolist(),p95_ae_px=np.quantile(pairs,.95,axis=0).tolist(),
                    edge_better=int((pairs[:,1]<pairs[:,0]).sum()),ties=int((pairs[:,0]==pairs[:,1]).sum()))
    return dict(n_trials=len(rows),n_output=sum(map(detected,rows)),matched=len(matched),
        surviving={s:sum(r['surviving']==s for r in matched) for s in ['left','right','both','neither']},
        paired=errors(matched),all_output_including_mismatch=errors([r for r in rows if detected(r)]))

def run():
    data=np.loadtxt(ROOT/'internal/dataset3/detections/cam5.txt',skiprows=1)
    assert np.array_equal(data[:,0],np.arange(1,N+1))
    truth={int(r[0]):tuple(r[1:3]) for r in data}
    with PRED.open() as f:
        preds=list(csv.DictReader(f))
    train=[r for r in preds if r['phase']=='cal']
    a=[r for r in preds if r['phase']=='test' and r['retained']=='both']
    assert len(train)==len(a)==N//20
    assert [int(r['frame']) for r in a]==list(range(SPLIT+10,N+1,10))
    b=[r for r in a if valid(truth[int(r['frame'])])]
    m=[r for r in b if close(r,truth[int(r['frame'])])]
    keep={int(r['frame']) for r in m if full_ok(get_box(r))}
    trials=[r for r in preds if r['retained']!='both' and int(r['frame']) in keep]
    assert len(trials)==6*len(keep)
    out=dict(n_cal=len(train),calibration_boxes=sum(full_ok(get_box(p)) for p in train),
             aspect_ratio=float(a[0]['aspect']),n_test=len(a),labels_inside=len(b),
             outputs_total=sum(map(detected,a)),outputs_inside=sum(map(detected,b)),matches=len(m),
             crop_eligible=len(keep),metrics_in_order=['midpoint','remaining_edge'],results={})
    for frac in FRACTIONS:
        q=[r for r in trials if float(r['fraction'])==frac]
        out['results'][str(frac)]={s:stats([r for r in q if (s=='combined' or r['retained']==s)],truth) for s in ['left','right','combined']}
    print({k:v for k,v in out.items() if k!='results'})
    for k,v in out['results'].items():
        print(k,v['combined'])
    (ROOT/'image_results.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    run()

