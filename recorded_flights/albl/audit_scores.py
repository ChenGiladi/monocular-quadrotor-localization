"""Independent reconstruction of paired estimates using only saved boxes and image labels."""
from csv import DictReader
from math import dist, isclose
import json
from pathlib import Path
from statistics import mean, median

base=Path(__file__).resolve().parent
gt=(base/'internal/dataset3/detections/cam5.txt').read_text().strip().splitlines()[1:]
xy=[(float(row.split()[1]),float(row.split()[2])) for row in gt]
with (base/'internal/predictions.csv').open() as f:
    all_rows=list(DictReader(f))
out=json.loads((base/'image_results.json').read_text())
def clean(row):
    if not row['w']:
        return False
    x,y,w,h=[int(row[s]) for s in ['x','y','w','h']]
    return x>=5 and y>=5 and x+w<=1915 and y+h<=427 and w>=4 and h>=2
ratio=median([int(r['w'])/int(r['h']) for r in all_rows if int(r['frame'])<=14040 and clean(r)])
assert ratio==1.2
ok=set()
segments={}
for r in all_rows:
    i=int(r['frame'])
    if i<=14040 or r['w']=='':
        continue
    x,y,w,h,o=[int(r[s]) for s in ['x','y','w','h','origin']]
    u,v=xy[i-1]
    if u==v==0 or v>=432:
        continue
    mid=x+o+w/2-.5
    if dist([mid,y+h/2-.5],[u,v])>24:
        continue
    side=r['retained']
    if side=='both':
        if clean(r): ok.add(i)
        continue
    if i not in ok:
        continue
    if side=='right' and x==0:
        est=o+w-.5-.5*ratio*h
    elif side=='left' and r['surviving']=='left':
        est=x-.5+.5*ratio*h
    else:
        est=mid
    assert isclose(est,o+float(r['edge']))
    key=str(float(r['fraction']))
    segments.setdefault(key,{}).setdefault(i,[]).append((abs(mid-u),abs(est-u)))
assert len(ok)==286
res={}
for k,values in segments.items():
    all_pairs=[pair for pairs in values.values() for pair in pairs]
    check=out['results'][k]['combined']['paired']
    assert len(all_pairs)==check['n']
    for j in range(2):
        assert isclose(mean(p[j] for p in all_pairs),check['mae_px'][j])
    both={i:p for i,p in values.items() if len(p)==2}
    both_mae=[mean(mean(pair[j] for pair in p) for p in both.values()) for j in range(2)]
    res[k]={'n_two_sided':len(both),'mae_px_midpoint_then_edge':both_mae,
        'frame_means_edge_better':sum(sum(pair[0]-pair[1] for pair in p)>0 for p in both.values())}
print(res)
(base/'both_sides.json').write_text(json.dumps(res,indent=2)+'\n')

