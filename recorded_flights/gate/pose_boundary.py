"""Pose sensitivity on unmodified views. The released checkpoint saw the flight partition.
Only the decision rule and the linear updates hold test flights out here.
"""
from pose import *
from pathlib import Path
def obtain(panel):
    import torch,cv2,hashlib
    from features import tensorize,make_model,t
    from concurrent.futures import ThreadPoolExecutor
    device='cuda' if torch.cuda.is_available() else 'cpu'
    lookup=t.read_archive()
    jobs={a:[] for a in AIRS}
    if panel=='natural_fit':
        sources=[('follow.csv','rgb','outputs/follow_trial.csv'),
                 ('height/mavfresh/fresh.csv','height/mavfresh','height/mavfresh/fresh_trial.csv')]
    else:sources=[('gate/mav/manifest.csv','gate/mav',None)]
    for src,folder,raw in sources:
        index=pd.read_csv(B.parent/src)
        if raw:
            d=pd.read_csv(B.parent/raw).query('cross==1 and fraction==1')
            index=index.merge(d[ID],on=ID,validate='one_to_one')
            index['cross']=1
        for r in index.itertuples():
            y=lookup[r.air,r.seq]
            center=t.optical(r.air,np.array(y['pos'][r.idx]),y['quat'][r.idx])
            info=dict(air=r.air,seq=r.seq,idx=r.idx,ref_x=center[0],ref_y=center[1],ref_z=center[2],
                cross=r.cross,uniform=r.uniform,fraction=1.,keep='both')
            jobs[r.air].append((info,B.parent/folder/'internal/raw'/r.air/'JPEGImages'/r.file,r.sha256))
    assert sum(map(len,jobs.values()))==(89 if panel=='natural_fit' else 723)
    def decode(job):
        rec,file,sha=job
        buf=file.read_bytes()
        assert hashlib.sha256(buf).hexdigest()==sha
        im=cv2.imdecode(np.frombuffer(buf,np.uint8),cv2.IMREAD_COLOR)
        return rec,tensorize(im,0,1920)
    results=[]
    for a in AIRS:
        cells=B/'internal'/f'{panel}_{a}.npz'
        if not cells.exists():
            x=[];p=[];records=[]
            model=make_model(a,device)
            with torch.inference_mode(),ThreadPoolExecutor(max_workers=3) as pool:
                for i in range(0,len(jobs[a]),4):
                    imgs=list(pool.map(decode,jobs[a][i:i+4]))
                    val=torch.from_numpy(np.stack([z[1] for z in imgs])).to(device).permute(0,3,1,2).contiguous().float()/255
                    for (rec,_),(j,k,c,u,h) in zip(imgs,model(val)):
                        x.append(h.copy());p.append(u.copy())
                        records.append(dict(**rec,scale=j,anchor=k,confidence=c,nfeat=len(h)))
                    if i%80==0:print(panel,a,i,len(jobs[a]),flush=True)
            del model
            torch.cuda.empty_cache()
            x=np.stack([np.pad(v,(0,max(map(len,x))-len(v))) for v in x])
            np.savez(cells,x=x,p=np.array(p,dtype='d'))
            pd.DataFrame(records).to_csv(cells.with_suffix('.csv'),index=False)
        g=pd.read_csv(cells.with_suffix('.csv'))
        with np.load(cells) as data:x,p=data['x'],data['p']
        if panel=='natural_fit':
            tr,X,P,Y=read(a,GROUPS)
            splits={s:i%4 for i,s in enumerate(sorted(tr.seq.unique()))}
            assert set(g.seq)<=set(tr.seq)
            pred=p.copy()
            for f,group in g.groupby(g.seq.map(splits)):
                q=tr[tr.seq.map(splits)!=f]
                pars,_,_,_=optimize(q,X,P,Y)
                pred[group.index]=update(group,x,p,pars)[group.index]
        else:pred=adapt(a,'all',g,x,p)
        results.append(measure(g,p,pred,a,panel).assign(cross=g.cross,uniform=g.uniform))
    pd.concat(results,ignore_index=True).to_csv(B/(panel+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
def compare():
    base=pd.read_csv(B/'pose.csv.gz').query("panel=='fit'")
    additional=pd.read_csv(B/'natural_fit.csv.gz')
    test=pd.read_csv(B/'natural_test.csv.gz')
    assert len(test)==723 and len(additional)==89
    rows=[]
    for name,d in [('artificial',base),('augmented',pd.concat([base,additional],ignore_index=True))]:
        assert set(map(tuple,d[F].values)).isdisjoint(map(tuple,test[F].values))
        fit=d[d.returned]
        gate=ExtraTreesRegressor(n_estimators=256,min_samples_leaf=10,max_features=1.,random_state=301226,n_jobs=1)
        gate.fit(fit[INPUT],fit.err0-fit.err1,sample_weight=1/fit.groupby(F).idx.transform('size'))
        for tag,v in [('systematic',test[test.uniform==1]),('boundary',test[test.cross==1]),
                       ('uniform_boundary',test[(test.cross==1)&(test.uniform==1)]),('extra_boundary',test[(test.cross==1)&(test.uniform==0)])]:
            z=v[v.returned].copy()
            z['switch']=(gate.predict(z[INPUT])>0).astype(int)
            z['policy']=np.where(z.switch,z.err1,z.err0)
            z['oracle']=np.minimum(z.err0,z.err1)
            a=z.groupby(F)[['err0','err1','policy','oracle','switch']].mean()
            r=dict(fit=name,train=len(fit),panel=tag,attempts=len(v),n0=v.n0.sum(),n1=v.n1.sum(),paired=len(z),flights=len(a),**a.mean().to_dict())
            for k in ['err0','err1']:
                s=(a.policy-a[k]).values
                r[k+'_diff']=s.mean()
                r[k+'_lo'],r[k+'_hi']=np.percentile(np.random.default_rng(301226).choice(s,(20000,len(s))).mean(1),[2.5,97.5])
            for act in (0,1):
                r[f'a{act}_helps']=int(((z.switch==act)&(z.err0>z.err1)).sum())
                r[f'a{act}_hurts']=int(((z.switch==act)&(z.err0<z.err1)).sum())
            rows.append(r)
    t=pd.DataFrame(rows)
    t.to_csv(O/'pose_boundary.csv',index=False)
    print(t.round(2).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        if '--fit' in sys.argv:obtain('natural_fit')
        if '--test' in sys.argv:obtain('natural_test')
        if '--compare' in sys.argv:compare()

