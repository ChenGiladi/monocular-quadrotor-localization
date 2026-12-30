"""Chronological tracker on a restricted observation schema and per-view backend interface."""
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
import argparse,time,sys
import numpy as np,pandas as pd
from prepare import PRIVATE,ROOT,HERE
import policy
FIELDS=['t','u','v','z','w','h','pixels','nflow','du','dv']
METHODS=['single','last','hold','motion','flow','flow_smooth']
@dataclass(frozen=True)
class Sample:
    t:float
    u:float
    v:float
    z:float
    w:float
    h:float
    pixels:float
    nflow:int
    du:float
    dv:float
    def point(self):
        return np.array([self.u,self.v,self.z],float)
    def observed(self):
        return np.isfinite([self.u,self.v,self.z,self.w,self.h]).all() and self.z>0 and min(self.w,self.h)>=8 and self.pixels>=128

class Tracker:
    """No access to images, experimental condition, masks before intervention, future observations or pose."""
    def __init__(self):
        self.time=None
        self.last=None
        self.history=[]
        self.shifts=[]
    def compatible(self,o):
        if not o.observed():return False
        if not self.history:return True
        prev=self.history[-1]
        dt=o.t-prev.t
        return (.65<=o.w/prev.w<=1.6 and .50<=o.h/prev.h<=2.
            and .45<=o.pixels/prev.pixels<=2.
            and np.hypot(o.u-prev.u,o.v-prev.v)<=max(100,.65*prev.w)+850*dt)
    def update(self,o):
        assert self.time is None or o.t>self.time
        if o.observed():self.last=o
        if self.last and o.t-self.last.t>.32:self.last=None
        if self.history and o.t-self.history[-1].t>.32:
            self.history=[];self.shifts=[]
        accept=self.compatible(o)
        if accept:
            if self.history and self.history[-1].t==self.time and o.nflow>=5:
                assert np.isfinite([o.du,o.dv]).all()
                self.shifts.append((o.t-self.time,o.du,o.dv,o.t))
            self.history=(self.history+[o])[-4:]
            self.shifts=[s for s in self.shifts if s[3]>self.history[0].t]
        self.time=o.t
        null=np.full(3,np.nan)
        out={'single':o.point() if o.observed() else null,'last':self.last.point() if self.last else null}
        if self.history:
            h=self.history
            p=h[-1]; age=o.t-p.t
            lin=np.zeros(2)
            if len(h)>=2:
                ts=np.array([r.t for r in h])
                dt=ts-ts.mean()
                xy=np.array([[r.u,r.v] for r in h])
                lin=(dt@xy)/(dt@dt)
            vel=lin
            if self.shifts:
                t,dx,dy,_=np.sum(self.shifts,axis=0)
                vel=np.array([dx/t,dy/t])
            hold=p.point()
            out['hold']=hold
            for key,speed in [('motion',lin),('flow',vel)]:
                target=hold.copy()
                target[:2]+=age*speed
                out[key]=target
            out['flow_smooth']=out['flow'].copy()
            out['flow_smooth'][2]=np.median([r.z for r in h[-3:]])
        else:
            age=np.nan
            for key in METHODS[2:]:out[key]=null
        return out,accept,age,len(self.shifts)

def predict(observations):
    state=Tracker()
    return [state.update(Sample(*vals)) for vals in observations]
def check_prefix(x,_results):
    # A new tracker sees the same prefix followed by fabricated detections.
    y=x.copy()
    for k in range(1,len(x)):
        y[k:]=x[k:]
        y[k:,1:7]=[100,100,3.,120,80,5400]
        y[k:,7:]=[0,np.nan,np.nan]
        changed=predict(y)
        for a,b in zip(_results[:k],changed[:k]):
            np.testing.assert_array_equal(np.array(list(a[0].values())),np.array(list(b[0].values())))
            np.testing.assert_array_equal(np.array(a[1:]),np.array(b[1:]))
        y[k:]=x[k:]
def input_data(src,known):
    views=pd.read_csv(src/'views.csv')
    if not known:
        raw=pd.read_csv(src/'blind.csv').set_index('view')
        views=views.set_index('view')
        views.loc[raw.index,raw.columns]=raw
        views=views.reset_index()
    return views
def gate_infer(inputs,models):
    pts=inputs.loc[inputs.returned==1,['air','u','v','w','h','side',*policy.SHAPE]]
    out=policy.decide(pts,models)
    assert out[['ug','v','zg']].notna().all().all()
    q=inputs.loc[pts.index,['view']].copy()
    q[['u','v','z']]=out[['ug','v','zg']].to_numpy()
    return q
def backend(g,obs):
    # External estimates must be original sensor pixels and axial depth in meters.
    assert set(['view','u','v','z']).issubset(obs.columns)
    assert obs.view.is_unique
    obs=obs.loc[obs.view.isin(g.view),['view','u','v','z']].dropna()
    assert set(obs.view)<=set(g.loc[g.returned==1,'view'])
    assert np.isfinite(obs[['u','v','z']]).all().all() and (obs.z>0).all()
    return g.drop(columns=['u','v']).merge(obs,on='view',how='left',validate='1:1')
def runone(src,g,model,obs,known=True,audit=False,nominal=False):
    streams=pd.read_csv(src/'streams.csv')
    if 'stream' in obs:
        # Temporal map predictors have different recovery histories for the same view.
        assert known
        assert obs.stream.is_unique and set(obs.stream)<=set(streams.index)
        q=obs[['stream','u','v','z']].dropna()
        d=streams.merge(g[['view','t','w','h','pixels','returned']],on='view',how='left',validate='m:1')
        assert d.view.equals(streams.view)
        d['stream']=np.arange(len(d))
        d=d.merge(q,on='stream',how='left',validate='1:1')
        assert d.loc[d.returned==0,'z'].isna().all()
        assert np.isfinite(q[['u','v','z']]).all().all() and (q.z>0).all()
        # For identical prefixes the same estimates must be returned.
        common=d[d.frame<4].groupby(['episode','frame'])[['u','v','z']]
        assert (common.max()-common.min()).fillna(0).to_numpy().max()<1.e-5
    else:
        inp=backend(g,obs)
        d=streams.merge(inp[['view','t','u','v','z','w','h','pixels']],on='view',validate='m:1')
    if nominal:d['t']=d.frame*.04
    if not known:
        # Flow in streams uses previous calibrated masks. Exclude from the blind comparison.
        d['nflow']=0;d['du']=np.nan;d['dv']=np.nan
    rows=[]
    for (ep,arm),s in d.groupby(['episode','arm'],sort=False):
        s=s.sort_values('frame')
        assert np.array_equal(s.frame.to_numpy(),np.arange(9))
        x=s[FIELDS].to_numpy(dtype=float)
        est=predict(x)
        if audit:check_prefix(x,est)
        for i,(out,accept,age,nflow) in enumerate(est):
            for method,p in out.items():
                if not known and method.startswith('flow'):continue
                rows.append((model,ep,arm,i,s.view.iloc[i],method,*p,int(accept),age,nflow))
    result=pd.DataFrame(rows,columns=['backend','episode','arm','frame','view','method','u','v','z','accepted','age','nflow_used'])
    common=result.query('frame<4').groupby(['episode','frame','method'])[['u','v','z']]
    assert (common.max()-common.min()).fillna(0).to_numpy().max()<1.e-5
    assert common.count().isin([0,3]).all().all()
    # Replace each future with arbitrary observations one prefix at a time if --audit is selected.
    print('verified',model,'episode count',d.episode.nunique(),'positions',len(result),'prefix test',audit,flush=True)
    return result
def run(opts):
    src=PRIVATE if opts.rank==3 else PRIVATE/f'rank{opts.rank}'
    assert (src/'ready.txt').is_file()
    calibrated=input_data(src,True)
    tables=[]
    if not opts.external_only:
        # Entire fit uses only the historical training flights.
        old=pd.read_csv(ROOT/'gate/measured.csv.gz')
        train=old[old.role=='fit'].copy()
        test=set(zip(calibrated.air,calibrated.seq))
        assert len(test)==41 and train.groupby(['air','seq']).ngroups==46
        assert test.isdisjoint(zip(train.air,train.seq))
        models=policy.fit(train)
        for known in [True,False]:
            g=calibrated if known else input_data(src,False)
            key='gate' if known else 'blind'
            obs=gate_infer(g,models)
            obs.to_csv(src/f'estimates_{key}.csv',index=False)
            tables.append(runone(src,g,key,obs,known,audit=opts.audit and known))
            if known:tables.append(runone(src,g,'nominal',obs,True,nominal=True))
    for arg in opts.external:
        name,path=arg.split('=',1)
        assert name.isidentifier()
        ext=pd.read_csv(path)
        tables.append(runone(src,calibrated,name,ext,audit=opts.audit))
    assert opts.output.isidentifier() and tables
    pd.concat(tables,ignore_index=True).to_csv(src/(opts.output+'.csv.gz'),index=False,compression={'method':'gzip','mtime':0})
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rank',type=int,default=3,choices=[1,2,3])
    ap.add_argument('--audit',action='store_true',help='replace future observations and verify prefix invariance')
    ap.add_argument('--external',action='append',default=[],help='name=path.csv with view,u,v,z or stream,u,v,z, no references')
    ap.add_argument('--external-only',action='store_true')
    ap.add_argument('--output',default='predictions')
    run(ap.parse_args())
