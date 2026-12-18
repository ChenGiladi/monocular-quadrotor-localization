"""A separate timing replay under live background load. Original receipts remain unchanged."""
import evaluation as ev
import json,shutil,numpy as np,hashlib
if __name__=='__main__':
    original=ev.OUT
    ev.OUT=original/'repeat'
    ev.OUT.mkdir(exist_ok=True)
    for name in ('test_all.json','test_rows.json'):shutil.copyfile(original/name,ev.OUT/name)
    rows,c=ev.extract('train')
    fit=ev.fit(rows)
    ev.benchmark(fit)
    ev.aggregate('test',True)
    expected={r['key']:r['xyz'] for r in json.loads((original/'test_rows.json').read_text())}
    times=json.loads((ev.OUT/'timing.json').read_text())
    err=[np.max(np.abs(np.array(estimate)-expected[v['key']][k])) for v in times.values() for k,estimate in v['xyz'].items()]
    assert len(err)==500
    ev.save('check.json',dict(compared=len(err),max_discrepancy_m=float(max(err))))
    print('maximum difference',max(err))
