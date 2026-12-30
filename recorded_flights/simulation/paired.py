"""Paired floor-minus-estimator diagnostics using the files from bearings.py."""
from pathlib import Path
import csv,json,sys
import numpy as np
p=Path(__file__).resolve().parent
base=Path(sys.argv[1])
result={}
for split in ['test','replica']:
    with (p/(split+'_bearings.csv')).open() as f:
        floor={row['scene']+'.'+row['index']:[float(row['median_ray_m']),float(row['box_ray_m'])] for row in csv.DictReader(f)}
    rows=json.loads((base/'results'/(split+'_rows.json')).read_bytes())
    assert set(floor)=={r['key'] for r in rows}
    ids=sorted({r['scene'] for r in rows})
    families=np.asarray([s.rsplit('_',1)[0] for s in ids])
    paired=np.asarray([np.mean([np.asarray(floor[r['key']])-r['errors']['support'] for r in rows if r['scene']==s],axis=0) for s in ids])*100
    rng=np.random.default_rng(25904)
    groups=[np.flatnonzero(families==k) for k in np.unique(families)]
    draws=np.concatenate([rng.choice(g,(10000,len(g))) for g in groups],axis=1)
    estimates=paired[draws].mean(1)
    result[split]=dict(mean_cm=paired.mean(0).tolist(),intervals_cm=np.percentile(estimates,[2.5,97.5],axis=0).T.tolist(),
                       positive_scenes=(paired>0).sum(0).tolist(),scenes=len(ids))
print(result)
(p/'paired.json').write_text(json.dumps(result,indent=2)+'\n')
