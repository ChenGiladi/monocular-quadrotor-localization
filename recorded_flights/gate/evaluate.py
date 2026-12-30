"""Replay all direction/depth gate outcomes from foreground measurements."""
from policy import *
import sys,time
from threadpoolctl import threadpool_limits
METHODS=['never','always','only_u','only_z','ratio_rule','gate','oracle']
AUX=['choose_u','choose_z','u0_loss','u1_loss','ug_loss','z0_loss','z1_loss','zg_loss','mid_deg','edge_deg','selected_deg']
def contrast(vals):
    v=np.asarray(vals,float)
    sample=np.random.default_rng(301226).choice(v,(20000,len(v))).mean(1)
    lo,hi=np.percentile(sample,[2.5,97.5])
    return dict(diff=v.mean(),lo=lo,hi=hi,wins=int((v<0).sum()),
        loo_min=(v.sum()-v.max())/(len(v)-1) if len(v)>1 else np.nan,
        loo_max=(v.sum()-v.min())/(len(v)-1) if len(v)>1 else np.nan)
def counts(g,on,y0,y1):
    a=g[on].to_numpy()==1
    gain=(g[y0]-g[y1]).to_numpy()
    return dict(n=len(g),apply=int(a.sum()),helps=int((a&(gain>1e-10)).sum()),
                hurts=int((a&(gain<-1e-10)).sum()),missed=int((~a&(gain>1e-10)).sum()),
                avoided=int((~a&(gain<-1e-10)).sum()),ties=int((abs(gain)<=1e-10).sum()))
def score_mav(raw,models):
    sys.path.insert(0,str(B.parent))
    from trial import K as cam,D as dist
    g=raw[raw.role=='test']
    assert len(g[g.fraction==1])==723 and g.groupby(F).ngroups==41
    usable=complete(g)
    metrics_frame=metrics(g[g.returned==1],models,cam,dist)
    q=metrics_frame.loc[usable.index]
    assert len(q)%7==0
    b=metrics_frame[(metrics_frame.fraction==1)&(metrics_frame.cross==1)]
    u=metrics_frame[(metrics_frame.fraction==1)&(metrics_frame.uniform==1)]
    measurements=metrics_frame[K+['cross','uniform','gu','gz']+METHODS+AUX].copy()
    measurements.to_csv(B/'internal/view_effects.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    report=[];effects=[];flights=[]
    for label,part in [('balanced',q),('systematic',u),('projected',b),('systematic_cross',b[b.uniform==1]),
                       ('targeted_cross',b[b.uniform==0]),*[(str(int(f*100)),q[q.fraction==f]) for f in [1,.75,.50,.25]]]:
        for nm,action,x,y in [('direction','choose_u','u0_loss','u1_loss'),('depth','choose_z','z0_loss','z1_loss')]:
            effects.append(dict(panel=label,component=nm,**counts(part,action,x,y)))
        image=part.groupby(ID+['fraction'])[METHODS+AUX].mean().groupby(ID).mean()
        fm=image.groupby(F).mean()
        e=fm.reset_index()
        e['flight_group']=e.air+'_'+e.seq.str.replace('/','_',regex=False)
        flights.append(e.drop(columns=['seq']).assign(panel=label))
        for group in ['all','mavic2','phantom4']:
            z=fm if group=='all' else fm[fm.index.get_level_values('air')==group]
            if not len(z):continue
            n=len(image) if group=='all' else (image.index.get_level_values('air')==group).sum()
            for label0 in METHODS:
                if label0=='gate':continue
                report.append(dict(panel=label,group=group,images=n,flights=len(z),base=label0,
                      **z.mean().to_dict(),**contrast(z.gate-z[label0])))
    pd.concat(flights).to_csv(O/'by_flight.csv',index=False)
    pd.DataFrame(effects).to_csv(O/'decisions.csv',index=False)
    a=pd.DataFrame(report)
    a.to_csv(O/'mav.csv',index=False)
    coverage=[]
    for family,j in [('fit',raw[raw.role=='fit']),('test',g)]:
        h=j[j.fraction==1]
        coverage.append(dict(role=family,flights=h.groupby(F).ngroups,originals=len(h),
            systematic=h.uniform.sum(),projected=h.cross.sum(),natural_mask=h.loc[h.cross==1,'returned'].sum(),
            eligible=(j.fraction==.5).sum()//2,complete=len(complete(j))//7,attempts=len(j),returned=j.returned.sum()))
    pd.DataFrame(coverage).to_csv(O/'coverage.csv',index=False)
    print(a.query("group=='all' and base=='always'")[['panel','images','flights']+METHODS+['diff','lo','hi']].round(3).to_string(index=False))
def outside(models):
    out=[];detail=[]
    for dataset,sub in [('ETH','other'),('DPJAIT','flights')]:
        path=B/sub/'manifest.csv'
        if not path.exists():continue
        allobs=pd.read_csv(path,dtype={'seq':str})
        if dataset=='ETH':allobs['recording']=allobs.seq
        for flight,h in allobs.groupby('recording'):
            g=h[h.returned==1].copy()
            if not len(g):continue
            if dataset=='DPJAIT':
                right=(g.hi-1-g.u-(g.w-1)/2<=5+1e-9).astype(int)
                left=(g.u-(g.w-1)/2-g.lo<=5+1e-9).astype(int)
                np.testing.assert_allclose(g.hi-1-g.u-(g.w-1)/2,g.right_gap,atol=1e-9,rtol=0)
                np.testing.assert_allclose(g.u-(g.w-1)/2-g.lo,g.left_gap,atol=1e-9,rtol=0)
                np.testing.assert_array_equal(right-left,g.contact)
                g['side']=g.contact
            g['touch']=(g.side!=0).astype(int)
            pair,dx,_=models
            g=choose(horizontal(g,pair[-1]),dx)
            for _,a in g.groupby('seq'):
                r=a.iloc[0]
                cam=np.array([[r.fx,0,r.cx],[0,r.fy,r.cy],[0,0,1.]])
                dist=np.array([r['d'+str(j)] for j in range(5)],float)
                if dataset=='DPJAIT':
                    ref=a[['ref_x','ref_y','ref_z']].values.astype(float)
                    uv=cv2.projectPoints(ref,np.zeros(3),np.zeros(3),cam,dist)[0].reshape(-1,2)
                    g.loc[a.index,'ref_u']=uv[:,0];g.loc[a.index,'ref_v']=uv[:,1]
                else:
                    ref=ray(a.assign(v=a.ref_v),a.ref_u,cam,dist)
                for name,u in [('mid',a.u),('edge',a.u1),('gate',a.ug)]:
                    g.loc[a.index,name+'_deg']=angle(ray(a,u,cam,dist),ref)
            fields=['choose_u','mid_deg','edge_deg','gate_deg']
            for name,u in [('mid',g.u),('edge',g.u1),('gate',g.ug)]:
                g[name+'_px']=distance(g,u)
                g[name+'_rel']=distance(g,u)/g.h
                fields.extend([name+'_px',name+'_rel'])
            for f,u in h.groupby('fraction'):
                gg=g[g.fraction==f]
                sel=gg.groupby(['seq','idx']).idx.transform('size')==(1 if f==1 else 2)
                z=gg[sel]
                avg=z.groupby(['idx','seq'])[fields].mean().groupby('idx').mean()
                on=counts(z,'choose_u','mid_rel','edge_rel')
                out.append(dict(dataset=dataset,recording=flight,width=f,attempts=len(u),returned=len(gg),
                    originals=z.groupby(['idx','seq']).ngroups,instants=len(avg),**on,**avg.mean().to_dict()))
            detail.append(g[['recording','seq','idx','fraction','keep','gu']+fields])
    if out:
        df=pd.DataFrame(out)
        df.to_csv(O/'transfer.csv',index=False)
        pd.concat(detail).to_csv(B/'internal/transfer_views.csv.gz',index=False,compression={'method':'gzip','mtime':0})
        print(df[['recording','width','attempts','returned','originals','apply','helps','hurts','mid_px','edge_px','gate_px']].round(3).to_string(index=False))
if __name__=='__main__':
    (B/'internal').mkdir(exist_ok=True)
    with threadpool_limits(limits=2):
        raw=pd.read_csv(B/'measured.csv.gz')
        assert not raw.duplicated(K).any()
        models=fit(raw)
        if '--outside-only' not in sys.argv:score_mav(raw,models)
        outside(models)

