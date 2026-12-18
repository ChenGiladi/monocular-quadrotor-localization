from pathlib import Path
import json,numpy as np
from collections import defaultdict
root=Path(__file__).resolve().parent
r=root/'results'
def load(n):return json.loads((r/(n+'.json')).read_text())
def summary():
    for s in 'dev test yaw scale latency'.split():
        if not (r/(s+'_summary.json')).exists():continue
        x=load(s+'_summary')
        print(s,x['n'],x['frames'],x['observed'],x['scenes'],x.get('nonpositive_z'))
        for k,v in x['methods'].items():
            if s!='test' and s!='latency' and k not in ['depth','support','enhanced','face_width','shadow_tree','box_censored']:continue
            print(k,*(np.round(v[p],5).tolist() for p in ['score','ratio','diff']),v['win'],round(v['p95_frame'],4))
        if s=='test':
            for k,g in {'clip':x['clipped'],'clear':x['clear'],**x['families']}.items():
                print(k,g['n'],g['observed'],{j:round(v,5) for j,v in g['mean'].items() if j in ['depth','enhanced','support','box_censored','face_width','box_union','width']})
    if (r/'radii.json').exists(): print(load('radii'))
def diagnostic():
    rows=load('test_rows')
    def mean(v):
        d=defaultdict(list)
        for rr,val in zip(rows,v):d[rr['scene']].append(val)
        return np.mean([np.mean(g) for g in d.values()])
    p=np.array([rr['gt'] for rr in rows]);ray=np.array([rr['xyz']['depth'] for rr in rows]);ray/=ray[:,2,None]
    z=(ray*p).sum(1)/(ray**2).sum(1)
    e=np.linalg.norm(p-ray*z[:,None],axis=1)
    v={'ray_floor':float(mean(e)),'worst':max(rows,key=lambda x:x['errors']['support'])['key'],'max':max(x['errors']['support'] for x in rows),
       'frame_illustration':next(x for x in rows if x['key']=='lateral_00.14')}
    for key in ['depth','support','enhanced','box_censored']:
        err=np.array([row['errors'][key] for row in rows])
        v[key]={'frame_median':float(np.median(err)),'p95':float(np.quantile(err,.95)),'above50':int(sum(err>.5))}
    print('diagnostic',v['ray_floor'],v['worst'],v['max'],v['support'],v['depth'],v['frame_illustration']['errors']['support'],v['frame_illustration']['errors']['depth'])
    (r/'diagnostic.json').write_text(json.dumps(v,indent=2))
if __name__=='__main__':
    summary()
    if (r/'test_rows.json').exists():diagnostic()
