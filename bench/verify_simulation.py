"""Simulated smoke test. Files are generated only under outputs/bench_test/."""
import csv
import json
import tempfile
import sys

sys.dont_write_bytecode = True
from bench import ROOT, DEFAULT_REPO, METHODS, FIELDS, score, write_csv, cv2, np, Path

if not __debug__:
    raise RuntimeError("Run without -O to keep verification active.")
repo = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REPO
private = ROOT.parent / 'outputs' / 'bench_test'
private.mkdir(parents=True,exist_ok=True)
work = Path(tempfile.mkdtemp(prefix='sim_', dir=private))
frozen = {r['key']: r for r in json.loads((repo / 'results/test_rows.json').read_text())}
entries = []
for name in ('lateral_00', 'diagonal_00'):
    with np.load(repo / 'data/test' / (name + '.npz'), allow_pickle=False) as d:
        K, images, truth = d['K'], d['rgb'], d['truth']
        for i in range(len(images)):
            filename = f'{name}.{i}.png'
            ok, png = cv2.imencode('.png', images[i, :, :, ::-1])
            assert ok
            (work / filename).write_bytes(png.tobytes())
            entries.append(dict(zip(FIELDS, [name, i, filename, K[0,0], K[1,1],
                                             K[0,2], K[1,2], *truth[i]])))
entries.append(dict(entries[0], run='missing_file_test', image='absent.png'))
manifest = work / 'simulated.csv'
write_csv(manifest, entries, FIELDS)
score(manifest, work / 'results', repo)
def read(name):
    with (work / 'results' / name).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
rows = read('frames.csv')
assert len(rows) == len(entries) and rows[-1]['status'] == 'unreadable'
diffs = []
for row in rows[:-1]:
    original = frozen.get(row['run'] + '.' + row['frame'])
    if not original:
        assert row['status'] == 'not_detected'
        continue
    assert row['status'] == 'paired'
    for m in METHODS:
        xyz = np.array([float(row[f'{m}_{c}_m']) for c in 'XYZ'])
        expected = np.asarray(original['xyz'][m])
        diffs.append(float(abs(xyz - expected).max()))
        np.testing.assert_allclose(xyz, expected, rtol=0, atol=1e-10)
        exp_err = 100 * np.linalg.norm(expected - original['gt'])
        np.testing.assert_allclose(float(row[m+'_cm']), exp_err, rtol=0, atol=1e-8)
for run in read('runs.csv'):
    selected = [r for r in rows if r['run']==run['run'] and r['status']=='paired']
    assert len(selected)==int(run['paired'])
    for m in METHODS:
        if selected:
            np.testing.assert_allclose(float(run[m+'_cm']),np.mean([float(r[m+'_cm']) for r in selected]))
        else:
            assert run[m+'_cm']==''
assert len(entries)==61 and len(rows)==61 and len(diffs)==174
assert sum(r['status']=='paired' for r in rows)==58
assert sum(r['status']=='not_detected' for r in rows)==2
assert sum(r['status']=='unreadable' for r in rows)==1
assert next(r for r in read('runs.csv') if r['run']=='missing_file_test')['paired']=='0'
msg = f'PASS | simulation only | {len(rows)-1} images | {len(diffs)} positions | max component difference {max(diffs):.3g} m | one intentional absent file'
(work / 'verification.txt').write_text(msg+'\n',encoding='utf-8')
print(work)
print(msg)
