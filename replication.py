"""Independent follow-up endpoint. Pre-specified here after exploring thresholds on 930000 seeds."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=dict(estimand='Fraction of detections with Euclidean center error strictly above 0.44 m (one body width). All detections pooled, bootstrap entire scenes retaining frame counts and misses. Only the depth+tree contrast primary. Ratio p_depth/p_parts, paired 95 percent stratified percentile interval. Test p_depth - 10*p_parts with positive two-sided 95 percent lower endpoint for a tenfold reduction. No pseudocounts, positive/zero is infinity. Report scene incidence as secondary and 0.22,0.305,0.61 as contextual cutoffs regardless of outcome.',
    scope='Secondary follow-up prompted by threshold exploration on main test. Independent seeds for confirmation. All estimators, selection, masks and fits unchanged. No physical interpretation as collision risk. No selection of a new mean-error comparator.',
    seeds=970000,per_family=40,rng=172026,resamples=20000,threshold=.44)
def collect():
    import collect as sim
    sim.SPLITS['replica']=(spec['seeds'],spec['per_family'])
    root=here/'data/replica'
    root.mkdir(exist_ok=True)
    rec={}
    for j in range(spec['per_family']):
        for k,fam in enumerate(sim.FAMILIES):
            p=root/f'{fam}_{j:02d}.npz'
            if not p.exists():np.savez_compressed(p,**sim.run('replica',k,j))
            with np.load(p) as d:
                rec[p.name]=[int(d['seed']),len(d['rgb']),hashlib.sha256(p.read_bytes()).hexdigest()]
        if j%5==4:print('replica',j+1,flush=True)
    (root/'index.json').write_text(json.dumps(dict(version=sim.mujoco.__version__,source=hashlib.sha256(Path(sim.__file__).read_bytes()).hexdigest(),records=rec),indent=1))
def report(out=here/'results'):
    rows=json.loads((out/'replica_rows.json').read_text());counts=json.loads((out/'replica_all.json').read_text())
    scenes=sorted(counts);assert len(scenes)==160
    fam=np.array([s.rsplit('_',1)[0] for s in scenes])
    rng=np.random.default_rng(spec['rng'])
    idx=np.column_stack([rng.choice(np.flatnonzero(fam==g),size=(spec['resamples'],(fam==g).sum())) for g in sorted(set(fam))])
    ids=np.array([scenes.index(r['scene']) for r in rows])
    hist=lambda w:np.bincount(ids,weights=w,minlength=len(scenes))
    n=hist(np.ones(len(ids)))
    dboot=n[idx].sum(1)
    result=dict(frames=sum(counts.values()),positive=len(rows),nscene=len(scenes),observed=int(sum(n>0)),thresholds={})
    def ci(a):return np.quantile(a,[.025,.975],method='inverted_cdf').tolist()
    for th in [.22,.305,.44,.61]:
        def exceed(k):return hist([int(r['errors'][k]>th) for r in rows])
        raw=exceed('support');den=raw[idx].sum(1)
        stats={}
        for k in rows[0]['errors']:
            num=exceed(k);boot=num[idx].sum(1)
            ratios=np.divide(boot,den,out=np.full(len(boot),np.inf),where=den>0)
            stats[k]=dict(events=int(num.sum()),scenes=int((num>0).sum()),risk=float(num.sum()/len(rows)),
                ratio=float(num.sum()/raw.sum()) if raw.sum() else 'inf',
                interval=[v if np.isfinite(v) else 'inf' for v in ci(ratios)],diff10=float((num.sum()-10*raw.sum())/len(rows)),diff10ci=ci((boot-10*den)/dboot),
                incidence=float(sum(num>0)/sum(n>0)))
        result['thresholds'][str(th)]=stats
        print(th,stats['support']['events'],stats['depth'],flush=True)
    (out/'replication.json').write_text(json.dumps(result,indent=1,allow_nan=False))
if __name__=='__main__':
    for arg in sys.argv[1:]:
        {'collect':collect,'report':report}[arg]()
