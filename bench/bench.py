"""Score rectified, 8-bit color frames with the frozen geometry observer."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
DEFAULT_REPO = ROOT.parent
METHODS = ('support', 'face_width', 'box_censored')
FIELDS = 'run,frame,image,fx,fy,cx,cy,X_m,Y_m,Z_m'.split(',')


def write_csv(path, rows, fields):
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def score(manifest, out, repo):
    src = repo / 'geometry' / 'observer.py'
    spec = importlib.util.spec_from_file_location('bench_observer', src)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    seen, runs, frames = set(), {}, []
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not set(FIELDS) <= set(reader.fieldnames):
            raise ValueError('Required columns: ' + ','.join(FIELDS))
        for lineno, data in enumerate(reader, 2):
            row = {k: (data[k] or '').strip() for k in FIELDS}
            if None in data or set(data) != set(FIELDS):
                raise ValueError(f'Line {lineno}: use only the columns in the template')
            key = row['run'], row['frame']
            if not all(row.values()) or key in seen:
                raise ValueError(f'Line {lineno}: empty field or duplicate run/frame')
            seen.add(key)
            values = np.array([float(row[k]) for k in FIELDS[3:]])
            fx, fy, cx, cy = values[:4]
            ref = values[4:]
            if not np.isfinite(values).all() or min(fx, fy, ref[2]) <= 0:
                raise ValueError(f'Line {lineno}: invalid calibration or reference')
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
            frames.append(row)
            runs.setdefault(key[0], []).append(row)
            try:
                image = (manifest.parent / row['image']).resolve()
                if not image.is_relative_to(manifest.parent.resolve()):
                    raise ValueError(f'Line {lineno}: keep images under the manifest folder')
                raw = image.read_bytes()
                bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
            except (OSError, cv2.error):
                bgr = None
            if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
                row['status'] = 'unreadable'
                continue
            result = model.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), K)
            if result is None:
                row['status'] = 'not_detected'
                continue
            row['status'] = 'paired'
            for method in METHODS:
                xyz = np.asarray(result[method], float)
                if xyz.shape != (3,) or not np.isfinite(xyz).all():
                    raise ValueError(f'Line {lineno}: invalid {method} estimate')
                for axis, x in zip('XYZ', xyz):
                    row[f'{method}_{axis}_m'] = float(x)
                row[method + '_cm'] = 100 * float(np.linalg.norm(xyz - ref))
    if not frames:
        raise ValueError('Manifest contains no rows')

    def counts(rows):
        n = {s: sum(r['status'] == s for r in rows)
             for s in ('unreadable', 'not_detected', 'paired')}
        return dict(listed=len(rows), missing=len(rows)-n['paired'], **n)

    by_run = []
    for run, rows in runs.items():
        stats = dict(run=run, **counts(rows))
        for method in METHODS:
            errors = [r[method + '_cm'] for r in rows if r['status'] == 'paired']
            stats[method + '_cm'] = float(np.mean(errors)) if errors else ''
        for method in METHODS[1:]:
            stats[method + '_minus_support_cm'] = (
                stats[method + '_cm'] - stats['support_cm'] if stats['paired'] else '')
        by_run.append(stats)
    summary = dict(**counts(frames), runs=len(runs),
                   observed_runs=sum(r['paired'] > 0 for r in by_run),
                   numpy=np.__version__, opencv=cv2.__version__,
                   observer_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest())
    summary['equal_run_mean_cm'] = {}
    for m in METHODS:
        means = [r[m + '_cm'] for r in by_run if r['paired']]
        summary['equal_run_mean_cm'][m] = float(np.mean(means)) if means else None
    # Whole-run pairs preserve correlation across frames in one traverse.
    summary['paired_run_differences_cm'] = {}
    observed = [r for r in by_run if r['paired']]
    if observed:
        delta = np.array([[r[m + '_minus_support_cm'] for m in METHODS[1:]] for r in observed])
        for j, m in enumerate(METHODS[1:]):
            summary['paired_run_differences_cm'][m] = dict(
                mean=float(delta[:,j].mean()), wins=int((delta[:,j] > 0).sum()),
                ties=int((delta[:,j] == 0).sum()), n=len(observed))
        # Descriptive pilot only. No independence assumption or confirmatory test.
    out.mkdir(parents=True, exist_ok=False)
    cols = [m + '_' + s for m in METHODS for s in ('X_m', 'Y_m', 'Z_m', 'cm')]
    write_csv(out / 'frames.csv', frames, FIELDS + ['status'] + cols)
    write_csv(out / 'runs.csv', by_run, list(by_run[0]))
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return frames, by_run, summary


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('manifest', type=Path)
    cli.add_argument('out', type=Path, help='New local output folder')
    cli.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    args = cli.parse_args()
    score(args.manifest, args.out, args.repo)
