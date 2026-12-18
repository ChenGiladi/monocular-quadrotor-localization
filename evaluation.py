"""Run localization on common images. Truth withheld until an entire split is predicted."""
import os,sys
from pathlib import Path
import numpy as np
import json,hashlib,csv,time,platform
from collections import defaultdict, Counter
from depth import HERE,data,red_drone_mask,model_load,summarize
from geometry import observer
from sklearn.ensemble import ExtraTreesRegressor
import sklearn,cv2
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
def save(name,v):
    (OUT/name).write_text(json.dumps(v,indent=1,allow_nan=False),encoding='utf8')
def mask_features(mask,K,s):
    y,x=np.nonzero(mask)
    w,h=np.ptp(x)+1,np.ptp(y)+1
    ray=np.array([(np.median(x)-K[0,2])/K[0,0],(np.median(y)-K[1,2])/K[1,1],1.])
    c=float(x.min()==0 or y.min()==0 or x.max()==mask.shape[1]-1 or y.max()==mask.shape[0]-1)
    z=np.log(K[0,0]/w)
    return np.array([s[0],z,np.log(h/w),*ray[:2],c,len(x)/(w*h),s[1],c*z]),ray
def truths(split):
    gt={}
    for path in sorted((HERE/'data'/split).glob('*.npz')):
        with np.load(path) as d:
            for i,v in enumerate(d['truth']):gt[f'{path.stem}.{i}']=v
    return gt
def extract(split):
    d=json.loads((HERE/'features'/(split+'.json')).read_text())
    assert d['identity']['checkpoint_sha256']=='ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124'
    values=d['values']
    rows=[];counts=Counter()
    for scene,i,rgb,K in data(split):
        counts[scene]+=1
        m=red_drone_mask(rgb)
        if not m.any():continue
        key=f'{scene}.{i}';sig=values[key]
        x,r=mask_features(m,K,sig)
        sh=observer.shadow_mask(rgb)
        xx,rr=mask_features(sh,K,sig)
        p=observer.predict(rgb,K)
        assert p and np.all(np.isfinite(list(p.values()))),key
        y,u=np.nonzero(m)
        rows.append(dict(scene=scene,key=key,x=x,ray=r,ext=xx,r2=rr,est=p,wfac=K[0,0]/(np.ptp(u)+1),clip=bool(x[5])))
    assert set(values)==set(v['key'] for v in rows)
    return rows,counts
def tree():
    return ExtraTreesRegressor(n_estimators=200,min_samples_leaf=3,random_state=25904,n_jobs=1)
def fit(rows):
    labels=truths('train')
    gt=np.stack([labels[v['key']] for v in rows])
    counts=Counter(v['scene'] for v in rows)
    wt=np.array([1/counts[v['scene']] for v in rows])
    a=np.stack([v['x'] for v in rows]);b=np.stack([v['ext'] for v in rows])
    z=np.log(np.clip(gt[:,2],.15,80))
    wid=np.array([v['wfac'] for v in rows])
    # fit effective width to squared axial error
    return dict(depth=tree().fit(a,z,sample_weight=wt),geometry=tree().fit(a[:,[1,2,3,4,5,6,8]],z,sample_weight=wt),
                enhanced=tree().fit(np.c_[a,b[:,[1,2,3,4,5,6,8]]],gt,sample_weight=wt),
                shadow_tree=tree().fit(np.c_[a[:,[1,2,3,4,5,6,8]],b[:,[1,2,3,4,5,6,8]]],gt,sample_weight=wt),
                fitted_width=float((wid*gt[:,2]*wt).sum()/(wid**2*wt).sum()))
def infer(rows,f):
    a=np.stack([v['x'] for v in rows]);b=np.stack([v['ext'] for v in rows]);r=np.stack([v['ray'] for v in rows]);ind=[1,2,3,4,5,6,8]
    preds=dict(depth=r*np.exp(np.clip(f['depth'].predict(a),np.log(.15),np.log(80)))[:,None],
               geometry=r*np.exp(np.clip(f['geometry'].predict(a[:,ind]),np.log(.15),np.log(80)))[:,None],
               enhanced=f['enhanced'].predict(np.c_[a,b[:,ind]]),
               shadow_tree=f['shadow_tree'].predict(np.c_[a[:,ind],b[:,ind]]),
               fitted_width=r*np.array([v['wfac']*f['fitted_width'] for v in rows])[:,None])
    for i,v in enumerate(rows):
        v['est'].update({k:ar[i] for k,ar in preds.items()})
def positions(split,rows,counts):
    gt=truths(split)
    results=[]
    for row in rows:
        t=gt[row['key']]
        points=row['est']
        errors={k:float(np.linalg.norm(p-t)) for k,p in points.items()}
        results.append(dict(key=row['key'],scene=row['scene'],clip=row['clip'],gt=t.tolist(),
                        xyz={k:np.asarray(p).tolist() for k,p in points.items()},errors=errors))
    save(split+'_rows.json',results)
    save(split+'_all.json',counts)
    return results
def interval(a,b,fn):
    return [float(fn(a,b)),*np.quantile(fn(a[boot],b[boot]),[.025,.975]).tolist()]
def aggregate(split,lat=False):
    global boot
    rows=json.loads((OUT/(split+'_rows.json')).read_text())
    counts=json.loads((OUT/(split+'_all.json')).read_text())
    if lat:
        times=json.loads((OUT/'timing.json').read_text())
        assert len(set(v['scene'] for v in rows))==len(times)
        rows=[dict(scene=s,errors={k:float(np.median(t)) for k,t in v['ms'].items()}) for s,v in times.items()]
    keys=list(rows[0]['errors'])
    scenes=sorted(set(v['scene'] for v in rows))
    families=np.array([s.rsplit('_',1)[0] for s in scenes])
    rng=np.random.default_rng(161226)
    boot=np.hstack([rng.choice(np.where(families==f)[0],size=(10000,sum(families==f))) for f in sorted(set(families))])
    def vec(rr,k):
        gs=defaultdict(list)
        for r in rr: gs[r['scene']].append(r['errors'][k])
        return np.array([np.mean(gs[s]) for s in sorted(gs)])
    def group(rr):
        return {'n':len(rr),'observed':len(set(r['scene'] for r in rr)),'mean':{k:float(vec(rr,k).mean()) for k in keys}} if rr else None
    reducer=np.median if lat else np.mean
    red=lambda a:reducer(a,axis=-1)
    b=vec(rows,'support')
    result=dict(n=len(rows),observed=len(scenes),frames=sum(counts.values()),scenes=len(counts),methods={})
    for k in keys:
        a=vec(rows,k)
        result['methods'][k]=dict(score=interval(a,b,lambda a,b:red(a)),ratio=interval(a,b,lambda a,b:red(a)/red(b)),
            diff=interval(a,b,lambda a,b:red(a)-red(b)),win=int(sum(a>b)),p95_scene=float(np.quantile(a,.95)),p95_frame=float(np.quantile([v['errors'][k] for v in rows],.95)))
    if not lat:
        result.update(clipped=group([r for r in rows if r['clip']]),clear=group([r for r in rows if not r['clip']]),
                      families={f:group([r for r in rows if r['scene'].rsplit('_',1)[0]==f]) for f in sorted(set(families))},
                      nonpositive_z=sum(v['gt'][2]<=0 for v in rows))
    print(split,result['n'],result['observed'],{k:round(v['score'][0],5) for k,v in result['methods'].items()},flush=True)
    save(('latency' if lat else split)+'_summary.json',result)
def benchmark(f):
    import torch
    import random
    net=model_load()
    cv2.setNumThreads(1)
    seq=defaultdict(list)
    for s,i,rgb,K in data('test'):
        if red_drone_mask(rgb).any():seq[s].append((i,rgb,K))
    samples=[(s,*v[len(v)//2]) for s,v in seq.items()]
    rng=random.Random(161226)
    def learned(rgb,K,key):
        m=red_drone_mask(rgb)
        sig=summarize(net.predict(rgb),m) if key=='depth' else [0,0]
        x,ray=mask_features(m,K,sig)
        inp=x if key=='depth' else x[[1,2,3,4,5,6,8]]
        return ray*np.exp(np.clip(f[key].predict(inp[None])[0],np.log(.15),np.log(80)))
    methods={'support':observer.support_only,'width':lambda rgb,K:observer._simple(red_drone_mask(rgb),K)[0],
             'geometry':lambda rgb,K:learned(rgb,K,'geometry'),'depth':lambda rgb,K:learned(rgb,K,'depth')}
    for j in range(12):
        for fn in methods.values():fn(*samples[j%len(samples)][2:])
    output={};keys=list(methods)
    for block in range(3):
        rng.shuffle(samples)
        for s,i,rgb,K in samples:
            rng.shuffle(keys)
            if s not in output: output[s]=dict(key=f'{s}.{i}',ms={k:[] for k in methods},xyz={})
            for k in keys:
                t=time.perf_counter_ns();v=methods[k](rgb,K);dt=(time.perf_counter_ns()-t)*1e-6
                assert v.shape==(3,) and np.isfinite(v).all()
                output[s]['ms'][k].append(dt)
                if k in output[s]['xyz']:assert np.allclose(v,output[s]['xyz'][k],rtol=0,atol=1e-10)
                output[s]['xyz'][k]=v.tolist()
        print('timed',block+1,flush=True)
    save('timing.json',output)
    save('timing_meta.json',dict(model=net.identity,python=platform.python_version(),platform=platform.platform(),cv=cv2.__version__,numpy=np.__version__,sklearn=sklearn.__version__))
if __name__=='__main__':
    if sys.argv[1]=='stats':
        for s in sys.argv[2:]:aggregate('test' if s=='timing' else s,s=='timing')
    else:
        train,c=extract('train')
        f=fit(train)
        print('fit',len(train),f['fitted_width'],flush=True)
        for split in sys.argv[1:]:
            if split=='timing':benchmark(f);aggregate('test',True);continue
            rows,counts=extract(split)
            infer(rows,f)
            positions(split,rows,counts)
            aggregate(split)
