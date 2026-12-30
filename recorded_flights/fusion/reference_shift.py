"""Sensitivity to reference choice on fixed detections, actions and predictions.

First use --prepare-dpj in the DPJAIT environment. Run the default evaluation
in the gate environment. For an offline replay, pass --cached there instead.
See REFERENCE.md for the estimands, source requirements and denominators.
"""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRIVATE = HERE / 'internal'
MAV = PRIVATE / 'reference_mav.csv.gz'
DPJ = PRIVATE / 'reference_dpj.npz'
OUT = HERE / 'results/reference_shift.csv'
FLIGHT = ['air','seq']
IMAGE = FLIGHT+['idx']
XYZ = ['ref_x','ref_y','ref_z']
UV = ['ref_u','ref_v']
STEPS = [0,-4,4,-1,1]


def prepare_dpj():
    """Keep the two predicted tracks fixed. Read marker identities only for scoring."""
    sys.path.insert(0,str(HERE/'track'))
    import gaps as g
    events = [e for cam in g.CAM for e in g.infer(cam,g.read_boxes(cam))]
    assert len(events)==116
    config = np.loadtxt(g.checked('cameras_calibration.csv'),delimiter=';',skiprows=1)
    c = g.ezc3d.c3d(str(g.checked(g.REC+'.c3d')))
    header = c['header']['points']
    assert header['first_frame']==0 and header['frame_rate']==100
    assert c['parameters']['POINT']['UNITS']['value']==['mm']
    labels = np.array([x.split(':')[0] for x in c['parameters']['POINT']['LABELS']['value']])
    names = sorted(set(labels))
    assert len(names)==2 and all((labels==k).sum()==5 for k in names)
    xyz = c['data']['points'][:3].transpose(2,1,0)*.001
    residual = c['data']['meta_points']['residuals'][0].T
    points = np.stack([xyz[:,labels==name] for name in names],axis=1)
    valid = np.stack([(residual[:,labels==name]>=0).all(axis=1) for name in names],axis=1)
    valid &= np.isfinite(points).all(axis=(2,3))
    assert len(points)==56508 and len(points[::4])==g.N-1
    # Convert the five individual markers to camera coordinates. The final
    # video timestamp has no marker data and remains missing.
    observed = {}
    cameras = {}
    for row in config:
        cam = str(int(row[0]))
        R = cv2.Rodrigues(row[4:7])[0]
        shift = row[1:4]*.001
        K = np.array([[row[7],0,row[8]],[0,row[7],row[9]],[0,0,1.]])
        D = np.r_[row[10:],0.]
        cameras[cam] = R,shift,K,D
        p = points[::4].mean(axis=2)@R.T+shift
        ok = valid[::4] & (p[:,:,2]>0)
        uv = np.full((g.N,2,2),np.nan)
        uv[:-1][ok] = cv2.projectPoints(p[ok],np.zeros(3),np.zeros(3),K,D)[0][:,0,:]
        observed[cam] = uv
    assert sorted(cameras)==list(g.CAM)

    markers=[]; intr=[]; dist=[]; predictions=[]; run_ids=[]
    def add(cam,t,k,run,pred):
        R,shift,K,D = cameras[cam]
        index = t*4 + np.asarray(STEPS)
        subset = np.full((len(index),5,3),np.nan)
        ok = (index>=0)&(index<len(points))
        ok[ok] &= valid[index[ok],k]
        subset[ok] = points[index[ok],k]@R.T+shift
        subset[subset.mean(axis=1)[:,2]<=0] = np.nan
        assert np.isfinite(subset[0]).all()
        markers.append(subset)
        intr.append(K)
        dist.append(D)
        predictions.append(pred)
        run_ids.append(run)
    with (ROOT/'gate/flights/manifest.csv').open(newline='') as fp:
        for row in csv.DictReader(fp):
            if float(row['fraction'])!=1:continue
            add(row['seq'],int(row['idx']),names.index(row['target']),0,np.full((2,2),np.nan))
            np.testing.assert_allclose(markers[-1][0].mean(axis=0),[float(row[k]) for k in XYZ],
                                       rtol=0,atol=1.e-10)
    assert len(markers)==67
    n=0
    for e in events:
        cam=e['camera']
        if not g.score(e,observed[cam])['complete']:continue
        n+=1
        start=e['start']
        ids=g.identities(e['seed'][0],observed[cam][start-1])
        for j,p in enumerate(e['predictions']):
            for track,k in enumerate(ids):
                add(cam,start+j,k,n,np.stack([p['motion'][track],p['hold'][track]]))
    assert n==47 and len(markers)==67+2*246
    np.savez_compressed(DPJ,markers=markers,run=run_ids,K=intr,D=dist,pred=predictions,
                        ticks=STEPS)
    print('Stored camera-space marker locations and fixed predictions',len(markers),n)

def prepare_mav(t,images):
    """Index earlier/later poses inside a flight, with no cross-flight neighbors."""
    import pandas as pd
    archive=t.read_archive()
    boundary=pd.read_csv(ROOT/'matched/results/boundary.csv.gz')
    natural=boundary[(boundary.group=='natural')&(boundary.visual=='yes')].dropna(
                     subset=['raw','trained','sil'])
    assert len(natural)==147
    table=[]
    for name,src in [('balanced',images),('crossings',natural)]:
        for key,g in src.groupby(FLIGHT):
            seq=archive[key]
            p,q,ts=map(np.asarray,(seq['pos'],seq['quat'],seq['t']))
            r=t.optical(key[0],p,q)
            u=t.project(key[0],p,q)[:,0]
            i=g.idx.to_numpy()
            if name=='balanced':
                np.testing.assert_allclose(r[i],g[XYZ],atol=1.e-10,rtol=0)
                np.testing.assert_allclose(u[i],g[UV],atol=1.e-8,rtol=0)
            for shift,scenario in [(0,'recorded'),(-1,'earlier'),(1,'later'),(0,'origin')]:
                if name=='crossings' and shift==0:continue
                k=i[(i+shift>=0)&(i+shift<len(ts))]
                j=k+shift
                assert (shift==0 or np.all((ts[j]-ts[k])*shift>0))
                target=r[j]
                uv=u[j]
                if scenario=='origin':
                    target=p[j]@t.A[:,:3].T+t.A[:,3]
                    uv=cv2.projectPoints(target,np.zeros(3),np.zeros(3),t.K,t.D)[0][:,0,:]
                    np.testing.assert_allclose(np.linalg.norm(target-r[k],axis=1),
                        np.linalg.norm(np.array(t.LIMITS[key[0]]).mean(axis=1)),atol=1.e-7,rtol=0)
                d=pd.DataFrame(target,columns=XYZ)
                d['air'],d['seq'],d['idx']=key[0],key[1],k
                d['panel'],d['scenario']=name,scenario
                d['dt_ms']=(ts[j]-ts[k])*1000
                d['d_cm']=100*np.linalg.norm(target-r[k],axis=1)
                d['d_px']=np.linalg.norm(uv-u[k],axis=1)
                table.append(d)
    windows=pd.read_csv(HERE/'track/internal/manifest.csv').sort_values(['episode','frame'])
    assert (windows.groupby('episode').size()==9).all() and len(windows)==1053
    z=windows.groupby('episode')[XYZ+UV+['t','idx']].diff()
    valid=z.idx.notna()
    assert (z.idx[valid]==1).all() and valid.sum()==936
    d=windows.loc[valid,IMAGE].copy()
    d['panel'],d['scenario']='episodes','earlier'
    d['dt_ms']=-1000*z.loc[valid,'t']
    d['d_cm']=100*np.linalg.norm(z.loc[valid,XYZ],axis=1)
    d['d_px']=np.linalg.norm(z.loc[valid,UV],axis=1)
    table.append(d)
    frame=pd.concat(table,ignore_index=True)
    assert not frame.duplicated(IMAGE+['panel','scenario']).any()
    frame.to_csv(MAV,index=False,compression={'method':'gzip','mtime':0})
    return frame


def describe(d,unit):
    x=np.asarray(d,float)
    assert np.isfinite(x).all()
    return {'median_'+unit:float(np.median(x)),'p95_'+unit:float(np.percentile(x,95)),
            'max_'+unit:float(x.max())}


def geometry_row(panel,scenario,d,total):
    return dict(dataset='MAV6D',panel=panel,scenario=scenario,
                units='transitions' if panel=='episodes' else 'images',
                eligible=total,n=len(d),flights=d.groupby(FLIGHT).ngroups,
                positions=len(d),**describe(abs(d.dt_ms),'dt_ms'),
                **describe(d.d_cm,'move_cm'),**describe(d.d_px,'move_px'))


def intervals(v):
    # Equal weight per flight and paired within every resampling draw.
    values=np.asarray(v,float)
    x=np.random.default_rng(301226).choice(values,(20000,len(values))).mean(axis=1)
    return np.percentile(x,[2.5,97.5])


def evaluate_mav(cached):
    import pandas as pd
    from threadpoolctl import threadpool_limits
    sys.path[:0]=[str(ROOT/'gate'),str(ROOT)]
    import policy as p
    import trial as t
    raw=pd.read_csv(ROOT/'gate/measured.csv.gz')
    usable=p.complete(raw[raw.role=='test'])
    assert len(usable)==3157 and usable.groupby(FLIGHT).ngroups==41
    images=usable.drop_duplicates(IMAGE)
    assert len(images)==451
    # Apply the unmodified fit once. Prediction never uses a test reference.
    with threadpool_limits(limits=2):
        model=p.fit(raw)
        observed=usable.drop(columns=['role','cross','uniform','fraction','keep','idx','seq',*XYZ,*UV])
        f=p.decide(observed,model)
        predictions={}
        for label,u,z in [('gate',f.ug,f.zg),('both',f.u1,f.z1),
                          ('depth',f.u,f.z1),('neither',f.u,f.z0)]:
            predictions[label]=p.ray(f,u,t.K,t.D)*z.to_numpy()[:,None]
    g=pd.read_csv(MAV,float_precision='round_trip') if cached else prepare_mav(t,images)
    labels=list(predictions)
    contrasts=[('gate','both'),('depth','neither'),('gate','depth')]
    benchmark=pd.read_csv(ROOT/'gate/results/mav.csv')
    original=benchmark[(benchmark.panel=='balanced')&(benchmark.group=='all')&
                       (benchmark.base=='always')].iloc[0]
    out=[]
    for (panel,scenario),h in g.groupby(['panel','scenario'],sort=False):
        row=geometry_row(panel,scenario,h,dict(balanced=451,crossings=147,episodes=936)[panel])
        if panel!='balanced':
            out.append(row)
            continue
        ref=h.set_index(IMAGE)[XYZ]
        v=usable[p.K+XYZ].copy()
        v['_row']=np.arange(len(v))
        v=v[v.set_index(IMAGE).index.isin(ref.index)].copy()
        assert len(v)==7*len(ref) and len(ref)==(450 if scenario=='later' else 451)
        y=ref.loc[v.set_index(IMAGE).index].to_numpy()
        x=v[XYZ].to_numpy()
        if scenario=='recorded':np.testing.assert_allclose(y,x,atol=1.e-10,rtol=0)
        displacement=100*np.linalg.norm(y-x,axis=1)
        for name,pred in predictions.items():
            estimate=pred[v['_row'].to_numpy()]
            v[name]=100*np.linalg.norm(estimate-y,axis=1)
            v['baseline_'+name]=100*np.linalg.norm(estimate-x,axis=1)
            assert (abs(v[name]-v['baseline_'+name])<=displacement+1.e-9).all()
        cols=labels+['baseline_'+x for x in labels]
        flights=(v.groupby(IMAGE+['fraction'])[cols].mean().groupby(IMAGE).mean()
                 .groupby(FLIGHT).mean())
        assert len(flights)==41
        if scenario=='recorded':
            np.testing.assert_allclose(flights[labels].mean(),
                [original.gate,original.always,original.only_z,original.never],atol=1.e-8,rtol=0)
        for a,b in contrasts:
            gap=flights[a]-flights[b]
            base=flights['baseline_'+a]-flights['baseline_'+b]
            delta=gap-base
            lo,hi=intervals(gap)
            dlo,dhi=intervals(delta)
            out.append(dict(**row,attempts=len(v),method=a,control=b,unit='cm',
                      method_error=flights[a].mean(),control_error=flights[b].mean(),
                      difference=gap.mean(),lo=lo,hi=hi,original_difference=base.mean(),
                      change=delta.mean(),change_lo=dlo,change_hi=dhi,wins=int((gap<0).sum())))
        if scenario=='origin':
            for name,sub in h.groupby('air'):
                out.append(geometry_row('origin_'+name,scenario,sub,len(sub)))
    return out

def evaluate_dpj():
    """Perturb only the scoring coordinate. Eligibility and identities remain fixed."""
    with np.load(DPJ,allow_pickle=False) as data:
        markers,run,K,D,pred=[data[k] for k in ('markers','run','K','D','pred')]
        np.testing.assert_array_equal(data['ticks'],STEPS)
    assert (run==0).sum()==67 and (run>0).sum()==492 and run.max()==47
    def project(points):
        return np.stack([cv2.projectPoints(q,np.zeros(3),np.zeros(3),k,d)[0][:,0,:]
                         for q,k,d in zip(points,K,D)])
    base=markers[:,0].mean(axis=1)[:,None,:]
    uv0=project(base)
    targets=[('recorded',0,base)]
    for tag,i in [('earlier',1),('later',2),('earlier_tick',3),('later_tick',4)]:
        targets.append((tag,STEPS[i]*10,markers[:,i].mean(axis=1)[:,None,:]))
    targets.append(('omit_one_marker',0,(5*base-markers[:,0])/4))
    with (HERE/'track/real_results/gaps.csv').open(newline='') as fp:
        score=next(r for r in csv.DictReader(fp) if r['panel']=='all')
    total=[]
    for scenario,ms,xyz in targets:
        uv=project(xyz)
        good=np.isfinite(uv).all(axis=(1,2))&np.isfinite(xyz).all(axis=(1,2))
        for panel in ['windows','gaps']:
            initial=(run==0) if panel=='windows' else (run>0)
            keep=initial&good
            if panel=='gaps':
                keep &= ~np.isin(run,run[initial&~good])
            d=100*np.linalg.norm(xyz[keep]-base[keep],axis=2)
            displacement=np.linalg.norm(uv[keep]-uv0[keep],axis=2)
            row=dict(dataset='DPJAIT_R04_D2',panel=panel,scenario=scenario,flights=1,
                 cameras=4,positions=d.size,replicas=xyz.shape[1],
                 median_dt_ms=abs(ms),p95_dt_ms=abs(ms),max_dt_ms=abs(ms),
                 **describe(d,'move_cm'),**describe(displacement,'move_px'))
            if panel=='windows':
                row.update(units='camera_windows',eligible=int(initial.sum()),n=int(keep.sum()))
            else:
                ids=np.unique(run[keep])
                # Average the two tracks and all gap frames, then average runs.
                # For the marker sensitivity average over omissions within each track.
                def errors(q):
                    dist=np.linalg.norm(pred[keep,:,None,:]-q[keep,None,:,:],axis=-1)
                    return np.stack([dist[run[keep]==j].mean(axis=(0,2)) for j in ids])
                err=errors(uv)
                before=errors(uv0)
                effect=err[:,0]-err[:,1]
                nominal=before[:,0]-before[:,1]
                if scenario=='recorded':
                    assert len(ids)==int(score['gap_n'])
                    np.testing.assert_allclose(err.mean(axis=0),
                        [float(score['gap_motion_px']),float(score['gap_hold_px'])],
                        atol=1.e-8,rtol=0)
                row.update(units='camera_runs',eligible=47,n=len(ids),
                           attempts=int(keep.sum()//2),method='motion',control='hold',
                           unit='px',method_error=err[:,0].mean(),control_error=err[:,1].mean(),
                           difference=effect.mean(),original_difference=nominal.mean(),
                           change=(effect-nominal).mean(),wins=int((effect<0).sum()))
            total.append(row)
    return total


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    options=ap.add_mutually_exclusive_group()
    options.add_argument('--prepare-dpj',action='store_true',help='prepare DPJAIT data in Python 3.12')
    options.add_argument('--cached',action='store_true',help='reuse the derived MAV6D geometries')
    args=ap.parse_args()
    PRIVATE.mkdir(exist_ok=True)
    if args.prepare_dpj:
        prepare_dpj()
        return
    if not DPJ.exists():
        ap.error('run --prepare-dpj first or supply its local cache')
    dpj=evaluate_dpj()
    rows=evaluate_mav(args.cached)+dpj
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open('w',newline='',encoding='utf8') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r['panel'],r['scenario'],r['n'],r.get('method',''),r.get('control',''),
              'median displacement (cm)',round(r['median_move_cm'],5),
              'contrast',round(r['difference'],6) if 'difference' in r else '')


if __name__=='__main__':
    main()
