"""One selected, unmodified two-drone crossing. Use Python 3.12 with the DPJAIT requirements.

The 17-frame gap is the absence of a second detector box. The three-frame
obscured subset is a visual selection within that interval. Neither implies
a per-pixel visibility annotation. Errors reference the projected mean of the
five markers above the rear airframe, so even isolated box centers can be offset.
Detector estimates and marker positions are joined only after tracking.
"""
from pathlib import Path
import csv,sys,hashlib,json,importlib.util
import numpy as np,cv2,ezc3d
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCE=ROOT/'gate/flights'
REC='R04_D2'; CAM='61016180'
SRC=SOURCE/'internal/data/Real_Data'/REC
FRAMES=tuple(range(3654,3689))
FPS=25
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def dump(file,rows):
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def detect():
    m=module('dpj_boxes',ROOT/'matched/external/prepare.py')
    m.SRC=SRC
    det=m.boxes(CAM)
    assert all(k in det for k in FRAMES)
    return [np.asarray(det[k],float).reshape(-1,7) for k in FRAMES]
def track(detections):
    # Rear target initialized by the smaller of the two observed first-frame boxes.
    first=detections[0]
    assert len(first)==2
    start=first[np.argmin(first[:,2]*first[:,3])]
    w,h=start[2:4]
    trusted=[]; rows=[]
    for j,boxes in enumerate(detections):
        vel=np.zeros(2)
        if len(trusted)>=2:
            ts=np.array([x[0] for x in trusted],float)
            center=np.array([x[1] for x in trusted])
            dt=ts-ts.mean()
            vel=dt@center/(dt@dt)
        if j==0:
            chosen=start
        else:
            prior=trusted[-1][1]+(j-trusted[-1][0])*vel
            candidates=[]
            for b in boxes:
                if b[6]<.5 or not (.5<=b[2]/w<=1.8 and .5<=b[3]/h<=1.8):continue
                if np.linalg.norm(b[4:6]-prior)>2*w:continue
                candidates.append(b)
            chosen=min(candidates,key=lambda b:np.linalg.norm(b[4:6]-prior)) if candidates else None
        if chosen is not None:
            observed=chosen[4:6].copy()
            trusted=(trusted+[(j,observed)])[-8:]
        last,hold=trusted[-1]
        estimate=hold+(j-last)*vel
        rows.append(dict(frame=FRAMES[j],t=j/FPS,boxes=len(boxes),updated=int(chosen is not None),gap_frames=j-last,
            gap_s=(j-last)/FPS,est_u=estimate[0],est_v=estimate[1],hold_u=hold[0],hold_v=hold[1],
            det_u=chosen[4] if chosen is not None else np.nan,det_v=chosen[5] if chosen is not None else np.nan,
            confidence=chosen[6] if chosen is not None else np.nan))
    return rows
def references():
    # Scores use the validated DPJAIT 4:1 timing and calibrated marker-centroid convention.
    cfg=np.loadtxt(SRC/'cameras_calibration.csv',delimiter=';',skiprows=1)
    row=next(x for x in cfg if str(int(x[0]))==CAM)
    K=np.array([[row[7],0,row[8]],[0,row[7],row[9]],[0,0,1.]])
    D=np.r_[row[10:],0.]
    c3d=ezc3d.c3d(str(SRC/(REC+'.c3d')))
    hd=c3d['header']['points']
    assert hd['frame_rate']==100 and hd['first_frame']==0
    assert c3d['parameters']['POINT']['UNITS']['value']==['mm']
    labels=c3d['parameters']['POINT']['LABELS']['value']
    group=np.array([s.split(':')[0] for s in labels])
    names=list(dict.fromkeys(group))
    assert len(names)==2
    ids=4*np.array(FRAMES)
    xyz=c3d['data']['points'][:3].transpose(2,1,0)[ids]*.001
    signs=c3d['data']['meta_points']['residuals'][0].T[ids]
    points=[]; refs={}
    for name in names:
        m=(group==name)
        assert m.sum()==5
        ok=(signs[:,m]>=0).all(axis=1)&np.isfinite(xyz[:,m]).all(axis=(1,2))
        world=xyz[:,m].mean(axis=1)
        pos=world@cv2.Rodrigues(row[4:7])[0].T+row[1:4]*.001
        uv=cv2.projectPoints(pos,np.zeros(3),np.zeros(3),K,D)[0].reshape(-1,2)
        ok&=pos[:,2]>0
        pts=np.column_stack([uv,pos[:,2]])
        pts[~ok]=np.nan
        refs[name]=pts
        points.append((world,ok,pos,uv))
    first=[refs[n][0,2] for n in names]
    assert np.isfinite(first).all() and abs(first[0]-first[1])>0
    rear=names[np.argmax(first)];front=names[np.argmin(first)]
    print('rear',rear,refs[rear][0],'front',front,refs[front][0],flush=True)
    return refs[rear],refs[front],row,points
def verify(row,points):
    sys.path.insert(0,str(SOURCE))
    v=module('dpj_geometry',SOURCE/'verify.py')
    for world,ok,pos,uv in points:
        for i in np.flatnonzero(ok):
            p,q=v.project(world[i],row)
            np.testing.assert_allclose(p,pos[i],rtol=1.e-10,atol=1.e-10)
            np.testing.assert_allclose(q,uv[i],rtol=1.e-10,atol=1.e-10)
    hashes=json.loads((SOURCE/'sources.json').read_text())
    for file in [REC+'.c3d','cameras_calibration.csv','dl_data/'+CAM+'.csv']:
        with (SRC/file).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==hashes['Real_Data/'+REC+'/'+file]
    print('source hashes, independent projections and all detector prefixes verified',flush=True)
def main():
    boxes=detect()
    rows=track(boxes)
    for n in range(1,len(rows)+1):
        z=track(boxes[:n])
        for a,b in zip(z,rows):np.testing.assert_array_equal(list(a.values()),list(b.values()))
    noobs=[r['frame'] for r in rows if not r['updated']]
    assert len(noobs)>0
    print('no accepted detection',noobs,flush=True)
    rear,front,row,points=references()
    assert np.linalg.norm([rows[0]['est_u']-rear[0,0],rows[0]['est_v']-rear[0,1]]) < np.linalg.norm(rear[0,:2]-front[0,:2])/2
    for j,r in enumerate(rows):
        for key,ref in [('rear',rear),('front',front)]:
            r[key+'_u'],r[key+'_v'],r[key+'_z']=ref[j]
            r[key+'_valid']=int(np.isfinite(ref[j]).all())
        q=rear[j,:2]
        for key in ['est','hold','det']:
            r[key+'_px']=np.linalg.norm([r[key+'_u']-q[0],r[key+'_v']-q[1]])
        r['separation_px']=np.linalg.norm(q-front[j,:2])
        r['phase']='gap' if r['frame'] in noobs else ('before' if r['frame']<min(noobs) else 'after')
    dump(HERE/'internal/real_trace.csv',rows)
    table=[]
    for tag in ['before','gap','obscured','after','all']:
        batch=[r for r in rows if tag=='all' or r['phase']==tag or (tag=='obscured' and 3670<=r['frame']<=3672)]
        valid=[r for r in batch if r['rear_valid']]
        mean=lambda k:np.mean([r[k] for r in valid]) if valid else np.nan
        table.append(dict(recording=REC,camera=CAM,period=tag,start=batch[0]['frame'],end=batch[-1]['frame'],n=len(batch),
            references=len(valid),detections=sum(r['updated'] for r in batch),est_px=mean('est_px'),hold_px=mean('hold_px'),
            difference_px=mean('est_px')-mean('hold_px'),min_separation_px=min((r['separation_px'] for r in valid if r['front_valid']),default=np.nan)))
    dump(HERE/'real_results/case.csv',table)
    for r in table:print(r,flush=True)
    verify(row,points)
if __name__=='__main__':main()
