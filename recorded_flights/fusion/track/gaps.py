"""Detector-only coasting and assignment audit. See GAPS.md for the estimand."""
from pathlib import Path
import csv, hashlib, json
import numpy as np
import cv2, ezc3d

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / 'gate/flights'
REC = 'R04_D2'
DATA = BASE / 'internal/data/Real_Data' / REC
CAM = ('55260362','56339527','60881257','61016180')
N, H = 14128, 8
METHODS = ('hold','motion')
W, HEIGHT = 1924, 1082

def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open('w', encoding='utf-8', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)

def checked(name):
    p=DATA/name
    hashes=json.loads((BASE/'sources.json').read_text())
    with p.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==hashes['Real_Data/'+REC+'/'+name]
    return p

def read_boxes(cam):
    out=[]
    with checked('dl_data/'+cam+'.csv').open() as f:
        for i,row in enumerate(csv.reader(f)):
            assert int(row[0])==i
            b=np.array([float(x) for x in row[1:] if x.strip()]).reshape(-1,7)
            assert np.isfinite(b).all() and np.all(b[:,2:4]>0)
            out.append(b[np.argsort(-b[:,6],kind='stable')])
    assert len(out)==N
    return out

def assign(pred, boxes):
    # Columns of perm identify detections in track order.
    distances=np.linalg.norm(pred[:,None,:]-boxes[None,:,4:6],axis=-1)
    cost=np.array([np.trace(distances),np.trace(distances[:,::-1])])
    if np.isclose(*cost,rtol=0,atol=1.e-9):
        return None
    return np.array([0,1]) if cost[0]<cost[1] else np.array([1,0])

def init(history):
    if len(history)!=H or any(len(b)!=2 for b in history):
        return 'history',None
    links=[]
    for b in history:
        x,y,w,h,u,v,c=b.T
        if np.any((c<.5)|(x<=0)|(y<=0)|(x+w>=W)|(y+h>=HEIGHT)):
            return 'quality',None
        if links:
            order=assign(links[-1][:,4:6],b)
            if order is None:
                return 'tie',None
            b=b[order]
        links.append(b)
    a=np.stack(links)
    t=np.arange(H)-(H-1)/2
    return 'ready',(a[-1], (t@a[:,:,4:6].reshape(H,4)/(t@t)).reshape(2,2))

def infer(cam, stream):
    # This state machine never sees markers, image labels, or the run length.
    history=[]
    events=[]
    active=None
    for i,b in enumerate(stream):
        if len(b)<2 and active is None:
            reason,seed=init(history)
            active=dict(camera=cam,start=i,end=i,init=reason,ret=None,seed=seed,
                        predictions=[],assoc={},assigned={})
            events.append(active)
        if active is not None:
            if active['seed'] is not None:
                last,velocity=active['seed']
                hold=last[:,4:6].copy()
                pred=dict(hold=hold,motion=hold+(i-active['start']+1)*velocity)
                if len(b)<2:
                    active['predictions'].append(pred)
                else:
                    active['prior']=pred
                    for m in METHODS:
                        order=assign(pred[m],b[:2])
                        if order is not None:
                            active['assoc'][m]=order
                            active['assigned'][m]=b[order,4:6]
            if len(b)<2:
                active['end']=i
            else:
                active['ret']=b[:2]
                active=None
        history=(history+[b])[-H:]
    return events

def references():
    config=np.loadtxt(checked('cameras_calibration.csv'),delimiter=';',skiprows=1)
    c=ezc3d.c3d(str(checked(REC+'.c3d')))
    header=c['header']['points']
    assert header['first_frame']==0 and header['frame_rate']==100
    assert c['parameters']['POINT']['UNITS']['value']==['mm']
    ids=np.array([s.split(':')[0] for s in c['parameters']['POINT']['LABELS']['value']])
    assert len(np.unique(ids))==2
    xyz=c['data']['points'][:3,:,::4].transpose(2,1,0)*.001
    flags=c['data']['meta_points']['residuals'][0,:,::4].T
    assert len(xyz)==N-1
    result={}
    for row in config:
        cam=str(int(row[0]))
        K=np.array([[row[7],0,row[8]],[0,row[7],row[9]],[0,0,1.]])
        uv=np.full((N,2,2),np.nan)
        for j,name in enumerate(np.unique(ids)):
            select=ids==name
            assert select.sum()==5
            p=xyz[:,select].mean(axis=1)@cv2.Rodrigues(row[4:7])[0].T+row[1:4]*.001
            ok=(flags[:,select]>=0).all(axis=1)&np.isfinite(p).all(axis=1)&(p[:,2]>0)
            uv[np.flatnonzero(ok),j]=cv2.projectPoints(p[ok],np.zeros(3),np.zeros(3),
                                                        K,np.r_[row[10:],0.])[0][:,0,:]
        result[cam]=uv
    assert sorted(result)==list(CAM)
    return result

def identities(b,q):
    # Scoring only. Require two distinct nearest identities within one box width.
    if not np.isfinite(q).all():return None
    d=np.linalg.norm(b[:,None,4:6]-q[None,:,:],axis=2)
    if np.any(np.isclose(d[:,0],d[:,1],atol=1.e-9,rtol=0)):return None
    ids=d.argmin(axis=1)
    if ids[0]==ids[1] or np.any(d.min(axis=1)>b[:,2]):return None
    return ids

def error(a,b):
    return np.linalg.norm(a-b,axis=-1).mean()

def score(e,uv):
    a,z=e['start'],e['end']+1
    row=dict(camera=e['camera'],start=a,end=z-1,length=z-a,init=e['init'],
             closed=int(e['ret'] is not None),ready=int(e['seed'] is not None),
             labeled=0,complete=0,closure=0,identifiable=0)
    if not row['ready']:return row
    last=e['seed'][0]
    ids=identities(last,uv[a-1])
    if ids is None:return row
    row['labeled']=1
    q=uv[a:z,ids]
    assert len(q)==len(e['predictions'])
    if np.isfinite(q).all():
        row['complete']=1
        row['minsep']=np.linalg.norm(q[:,0]-q[:,1],axis=1).min()
        for m in METHODS:
            row['gap_'+m]=error(np.stack([p[m] for p in e['predictions']]),q)
    if not row['closed'] or not np.isfinite(uv[z]).all():return row
    row['closure']=1
    for m in METHODS:
        row['prior_'+m]=error(e['prior'][m],uv[z,ids])
        if m in e['assigned']:
            row['assigned_'+m]=error(e['assigned'][m],uv[z,ids])
    returned=identities(e['ret'],uv[z])
    if returned is None:return row
    row['identifiable']=1
    for m in METHODS:
        row['id_'+m]=('tie' if m not in e['assoc'] else
                      'correct' if np.array_equal(returned[e['assoc'][m]],ids) else 'swap')
    return row

def intervals(rows):
    # Maximal unions under actual temporal overlap, including transitive overlaps.
    end=-1
    n=0
    for r in sorted(rows,key=lambda x:x['start']):
        if r['start']>end:n+=1
        end=max(end,r['end'])
    return n

def aggregate(name,rows):
    s=dict(recording=REC,panel=name,runs=len(rows),intervals=intervals(rows),
           frames=sum(r['length'] for r in rows),longest=max((r['length'] for r in rows),default=0))
    for k in ('ready','closed','labeled','complete','closure','identifiable'):
        s[k]=sum(r[k] for r in rows)
    for k in ('history','quality','tie'):
        s['excluded_'+k]=sum(r['init']==k for r in rows)
    good=[r for r in rows if r['complete']]
    s['scored_intervals']=intervals(good)
    s['scored_frames']=sum(r['length'] for r in good)
    s['median_minsep_px']=np.median([r['minsep'] for r in good]) if good else ''
    for k in ('gap','prior','assigned'):
        obs=np.array([[r[k+'_'+m] for m in METHODS] for r in rows
                       if all(k+'_'+m in r for m in METHODS)]).reshape(-1,2)
        s[k+'_n']=len(obs)
        if len(obs):
            s[k+'_hold_px'],s[k+'_motion_px']=obs.mean(axis=0)
            d=obs[:,1]-obs[:,0]
            s[k+'_delta_px']=d.mean()
            s[k+'_median_delta_px']=np.median(d)
            s[k+'_motion_wins']=int((d<0).sum())
            s[k+'_hold_wins']=int((d>0).sum())
    for m in METHODS:
        for value in ('correct','swap','tie'):
            s[m+'_'+value]=sum(r.get('id_'+m)==value for r in rows)
        assert sum(s[m+'_'+v] for v in ('correct','swap','tie'))==s['identifiable']
    s['both_correct']=sum(r.get('id_hold')==r.get('id_motion')=='correct' for r in rows)
    return s

def main():
    events=[]
    for cam in CAM:
        stream=read_boxes(cam)
        local=infer(cam,stream)
        # Verify forecasts on prefixes cut immediately before the return.
        for e in local:
            a,z=e['start'],e['end']+1
            if e['seed'] is None:continue
            prefix=infer(cam,stream[a-H:z])[-1]
            assert prefix['ret'] is None and len(prefix['predictions'])==z-a
            for p,b in zip(prefix['predictions'],e['predictions']):
                for m in METHODS:np.testing.assert_array_equal(p[m],b[m])
        assert sum(e['end']-e['start']+1 for e in local)==sum(len(b)<2 for b in stream)
        events+=local
    ref=references()
    rows=[score(e,ref[e['camera']]) for e in events]
    tables=[aggregate('all',rows)]
    for cam in CAM:
        tables.append(aggregate(cam,[r for r in rows if r['camera']==cam]))
    for name,rule in [('shorter_than_history',lambda r:r['length']<H),
                      ('at_least_history',lambda r:r['length']>=H)]:
        tables.append(aggregate(name,[r for r in rows if rule(r)]))
    # Sensitivity excludes the displayed 35-frame time span across all cameras.
    # Exclude any run whose input history, gap or return intersects that span.
    independent=[r for r in rows if r['end']+1<3654 or r['start']-H>3688]
    tables.append(aggregate('outside_illustration',independent))
    write(HERE/'internal/gap_runs.csv',rows)
    write(HERE/'real_results/gaps.csv',tables)
    for r in tables:print(r,flush=True)

if __name__=='__main__':main()
