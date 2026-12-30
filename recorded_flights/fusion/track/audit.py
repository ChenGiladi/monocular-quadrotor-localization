"""Independent checks on calibration, coverage, still and temporal interfaces, scores and paired flight intervals."""
import sys,importlib.util,argparse
from pathlib import Path
from collections import Counter
import numpy as np,pandas as pd
from prepare import ROOT,PRIVATE,HERE,tr
from track import runone,input_data
from score import reference,metrics,F,KEY
def verify_trials(src):
    s=pd.read_csv(PRIVATE/'manifest.csv')
    t=pd.read_csv(src/'views.csv')
    q=s[s.episode.isin(t.episode)]
    sel=pd.read_csv(PRIVATE/'selection.csv')
    assert len(sel)==451 and sel.selected.sum()==117
    assert (q.groupby('episode').size()==9).all() and len(q)==q.sha256.nunique()==q.label_sha.nunique()
    assert q.groupby(F).ngroups==41
    assert not q.duplicated(F+['idx']).any()
    assert (q.groupby('episode').idx.diff().dropna()==1).all()
    assert (q.pose_diff.abs()<1.e-10).all()
    np.testing.assert_allclose(q.t,(q.stamp-q.groupby('episode').stamp.transform('first'))*1.e-9,atol=1.e-12)
    dt=q.groupby('episode').t.diff().dropna()
    assert (dt>0).all() and (dt<=.12).all()
    print('checked',len(q),'source frames, dt ms',1000*dt.min(),1000*dt.median(),1000*dt.max())
    for name in ['follow.csv','height/mavfresh/fresh.csv','gate/mav/donors.csv']:
        g=pd.read_csv(ROOT/name)
        assert set(zip(g.air,g.seq)).isdisjoint(zip(q.air,q.seq))
        assert set(g.sha256).isdisjoint(q.sha256)
    previous=pd.read_csv(ROOT/'gate/mav/manifest.csv')
    z=previous.merge(q,on=F+['idx'],suffixes=('','_now'))
    for col in ['file','sha256','label_sha']:assert (z[col]==z[col+'_now']).all()
    assert len(z)>=q.episode.nunique()
    print('matched existing',len(z),'source and label digests')
    spec=importlib.util.spec_from_file_location('geometry_audit',ROOT/'gate/mav/audit.py')
    audit=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.geometry(q.assign(cross=0).to_dict('records'))
    assert len(t)==15*q.episode.nunique() and np.array_equal(t.view,np.arange(len(t)))
    st=pd.read_csv(src/'streams.csv')
    assert len(st)==len(q)*3
    assert st.groupby(KEY).view.nunique().eq(np.where(st.groupby(KEY).size().index.get_level_values('frame').isin([4,5,6]),3,1)).all()
    p=reference(src)
    panel=p[p.condition!='clean']
    assert (panel.x0>=8).all() and (panel.y0>=8).all() and (panel.x1<=1912).all() and (panel.y1<=1072).all()
    assert (panel.groupby(['episode','condition'])[['x0','y0','x1','y1']].nunique()==1).all().all()
    assert ((panel.covered>=0)&(panel.covered<=panel.pixels_clean)).all()
    clean=t[t.condition=='clean'][KEY+['pixels']]
    chk=panel.merge(clean,on=KEY)
    assert np.array_equal(chk.pixels_clean,chk.pixels)
    print('verified panels',panel.groupby('condition').strict.agg(['size','sum']))
    for key,shape in [('rgb',(216,384,3)),('mask',(108,192))]:
        v=np.load(src/(key+'.npy'),mmap_mode='r')
        assert v.dtype==np.uint8 and v.shape==(len(t),*shape)
        if key=='mask':assert np.array_equal(v.any(axis=(1,2)),t.returned==1)
        print(key,v.shape,flush=True)
def verify_pred(src):
    raw=pd.read_csv(src/'predictions.csv.gz')
    g=input_data(src,True)
    s=pd.read_csv(src/'streams.csv')
    e=pd.read_csv(src/'estimates_gate.csv')
    e=s[['view']].merge(e,on='view',how='left',validate='m:1').reset_index(names='stream')
    fake=runone(src,g,'gate',e,audit=False)
    p=raw[raw.backend=='gate'].reset_index(drop=True)
    pd.testing.assert_frame_equal(fake,p,check_exact=False,atol=1.e-9,rtol=1.e-9)
    # Ensure predictions are independent of reference fields and experimental labels.
    blank=g[['view','t','w','h','pixels','returned']]
    repeat=runone(src,blank,'gate',e,audit=False)
    pd.testing.assert_frame_equal(repeat,p,check_exact=False,atol=1.e-9,rtol=1.e-9)
    a=p[p.method=='single'].merge(e.drop_duplicates('view'),on='view',how='left',validate='m:1',suffixes=('','_in'))
    np.testing.assert_allclose(a[['u','v','z']],a[['u_in','v_in','z_in']],equal_nan=True,atol=1.e-9)
    for arm in ['clean','narrow','wide']:
        y=p[p.arm==arm]
        hold=y[y.method=='hold'].sort_values(KEY)
        for method in ['motion','flow']:
            q=y[y.method==method].sort_values(KEY)
            np.testing.assert_allclose(q.z,hold.z,equal_nan=True)
            np.testing.assert_array_equal(q.accepted,hold.accepted)
        for _,ep in hold.groupby('episode'):
            prev=None
            for r in ep.itertuples():
                if r.accepted:prev=r
                elif prev and np.isfinite(r.z):
                    np.testing.assert_array_equal([r.u,r.v,r.z],[prev.u,prev.v,prev.z])
    print('passed restricted input, view/stream equality, acceptance and carry checks',flush=True)
def verify_scores(src,dest):
    d=pd.read_csv(src/('scored_'+dest.name+'.csv.gz'))
    # Independent projection loss and bootstrap calculation, using raw resampled flight indices.
    pairs=pd.read_csv(dest/'paired.csv')
    for key,g in d.groupby('backend'):
        for arm,phase in [('narrow','strict'),('wide','strict'),('clean','during'),('wide','recovery')]:
            e=g[(g.arm==arm)&(g.frame.between(4,6) if phase!='recovery' else g.frame>6)]
            if phase=='strict':e=e[e.strict]
            method='flow' if key!='blind' else 'motion'
            for base,term in [('hold','xyz_cm'),('single','within50')]:
                w=e.pivot(index=F+KEY,columns='method',values=term)[[method,base]].dropna()
                deltas=(w[method]-w[base]).groupby(level=F).mean().to_numpy()
                n=len(deltas)
                ids=np.random.default_rng(301226).integers(n,size=(10000,n),dtype=np.int16)
                lo,hi=np.quantile(deltas[ids].mean(axis=1),[.025,.975])
                r=pairs[(pairs.backend==key)&(pairs.arm==arm)&(pairs.phase==phase)&(pairs.metric==term)&(pairs.method==method)&(pairs.base==base)]
                assert len(r)==1 and r.flights.iloc[0]==n
                np.testing.assert_allclose(r[['delta','lo','hi']].values[0],[deltas.mean(),lo,hi],atol=2.e-7,rtol=1.e-7)
        print('paired intervals checked',key,flush=True)
def verify_kalman():
    # Independent covariance update and row order, using only the released covariance matrices.
    kf=HERE/'kalman_results'
    p=pd.read_csv(PRIVATE/'kalman.csv.gz')
    cov=pd.read_csv(kf/'covariances.csv').sort_values(['i','j'])
    R,V,A=[cov[cov.parameter==name].value.to_numpy().reshape(3,3) for name in ['R','V','A']]
    assert all(np.linalg.eigvalsh(c).min()>0 for c in (R,V,A))
    t=pd.read_csv(PRIVATE/'views.csv').set_index('view').t
    for backend in ['gate','blind']:
        e=pd.read_csv(PRIVATE/('estimates_'+backend+'.csv'))
        uv=e[['u','v']].to_numpy()
        import cv2
        xy=cv2.undistortPoints(uv.reshape(-1,1,2),tr.K,tr.D).reshape(-1,2)
        observed={v:q for v,q in zip(e.view,np.column_stack([xy,np.ones(len(e))])*e.z.to_numpy()[:,None])}
        for (method,arm,ep),g in p[p.backend==backend].groupby(['method','arm','episode']):
            assert list(g.frame)==list(range(9))
            limit=11.344866730144373 if method=='kf99' else np.inf
            valid=None
            for i,j in enumerate(g.itertuples()):
                now=t.loc[j.view]
                z=observed.get(j.view)
                ok=False
                if valid is None or now-valid>.32:
                    if z is not None:
                        state=np.r_[z,[0.,0.,0.]]
                        P=np.zeros((6,6));P[:3,:3]=R;P[3:,3:]=V
                        valid=now;ok=True
                else:
                    h=now-previous
                    I=np.eye(3)
                    Fmat=np.block([[I,h*I],[0.*I,I]])
                    Q=np.block([[h**4*.25*A,h**3*.5*A],[h**3*.5*A,h*h*A]])
                    state=Fmat@state
                    P=Fmat@P@Fmat.T+Q
                    if z is not None:
                        r=z-state[:3]
                        S=P[:3,:3]+R
                        inv=np.linalg.inv(S)
                        test=r@inv@r
                        assert np.isclose(test,j.nis,rtol=1.e-8,atol=1.e-8)
                        if test<=limit:
                            K=P[:,:3]@inv
                            state=state+K@r
                            P=P-K@S@K.T
                            valid=now;ok=True
                assert ok==bool(j.accepted)
                if valid is not None:
                    assert np.allclose(state[:3],[j.x,j.y,j.z],rtol=1.e-8,atol=1.e-8)
                previous=now
        print('independent innovation and covariance updates verified',backend,flush=True)
    paired=pd.read_csv(kf/'paired.csv')
    ref=pd.read_csv(PRIVATE/'manifest.csv').set_index(KEY)
    target=ref[['ref_x','ref_y','ref_z']].reindex(p.set_index(KEY).index).to_numpy()
    p['err']=100*np.linalg.norm(p[['x','y','z']].to_numpy()-target,axis=1)
    p['air']=ref.air.reindex(p.set_index(KEY).index).to_numpy()
    p['seq']=ref.seq.reindex(p.set_index(KEY).index).to_numpy()
    for (backend,arm),q in p[p.frame.between(4,6)].groupby(['backend','arm']):
        block=q.pivot(index=F+KEY,columns='method',values='err').dropna()
        delta=(block.kf99-block.kf_open).groupby(level=F).mean().to_numpy()
        ix=np.random.default_rng(301226).integers(len(delta),size=(10000,len(delta)),dtype=np.int16)
        lo,hi=np.percentile(delta[ix].mean(axis=1),[2.5,97.5])
        r=paired[(paired.backend==backend)&(paired.arm==arm)&(paired.phase=='during')&(paired.method=='kf99')&(paired.base=='kf_open')&(paired.metric=='xyz_cm')]
        assert len(r)==1
        np.testing.assert_allclose(r[['delta','lo','hi']].values[0],[delta.mean(),lo,hi],atol=1.e-7)
    print('Kalman comparisons verified')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--rank',type=int,default=3)
    ap.add_argument('--scores',nargs='*',default=['results'])
    ap.add_argument('--input-only',action='store_true')
    ap.add_argument('--scores-only',action='store_true')
    ap.add_argument('--kalman-only',action='store_true')
    a=ap.parse_args()
    if a.kalman_only:
        verify_kalman()
        sys.exit(0)
    src=PRIVATE if a.rank==3 else PRIVATE/f'rank{a.rank}'
    if not a.scores_only:verify_trials(src)
    if not a.input_only and not a.scores_only:verify_pred(src)
    if not a.input_only:
        for d in a.scores:verify_scores(src,(HERE if a.rank==3 else src)/d)
    print('all requested checks passed')
