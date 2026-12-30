"""Recompute paired scene means from frozen simulation predictions and the original timestamps."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

MANIFEST = 'a8b0a07243fe1409939c8e5eb57a5a25e481eb8d2e0a0c42fd3c338dcb836fd0'
METHODS = ('support', 'depth', 'enhanced')
SPLITS = ('test', 'yaw', 'scale')
LABELS = ('visible_cm', 'depth_cm', 'two_mask_depth_cm',
          'depth_minus_visible_cm', 'two_mask_depth_minus_visible_cm')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(root):
    manifest = (root / 'reference.sha256').read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == MANIFEST, 'Wrong simulation release')
    digests = {name: h for h, name in (v.split('  ', 1) for v in manifest.decode().splitlines())}

    def read(name):
        raw = (root / name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == digests[name], 'Changed input ' + name)
        return raw

    totals = {s: json.loads(read(f'results/{s}_all.json')) for s in SPLITS}
    panel = sorted(totals['yaw'])
    require(len(panel) == 32 and set(panel) == totals['scale'].keys()
            and set(panel) <= totals['test'].keys(), 'Unexpected scene panel')
    samples, times, refs = {}, {}, {}
    seeds = {}
    for split in SPLITS:
        time_stamps, truth = {}, {}
        for scene in panel:
            with np.load(io.BytesIO(read(f'data/{split}/{scene}.npz')), allow_pickle=False) as data:
                seed = int(data['seed'])
                require(seed == seeds.setdefault(scene, seed), 'Mismatched scene seed')
                require(str(data['family']) == scene.rsplit('_', 1)[0], 'Wrong motion family')
                angle, size = abs(np.degrees(float(data['angle']))), abs(float(data['scale']) - 1)
                np.testing.assert_allclose([angle, size],
                                           [30 if split == 'yaw' else 0, .15 if split == 'scale' else 0],
                                           rtol=0, atol=1e-7)
                t, positions = data['t'], data['truth']
                require(len(t) == len(positions) == totals[split][scene] and np.all(np.diff(t) > 0),
                        'Unexpected scene timestamps')
                for i, value in enumerate(t):
                    key = f'{scene}.{i}'
                    time_stamps[key] = (scene, float(value))
                    truth[key] = positions[i]

        errors = {}
        for record in json.loads(read(f'results/{split}_rows.json')):
            scene = record['scene']
            if scene not in panel:
                continue
            key = record['key']
            require(key in truth and time_stamps[key][0] == scene, 'Detection outside the scene')
            stamp = time_stamps[key]
            require(stamp not in errors, 'Duplicate detection')
            np.testing.assert_array_equal(record['gt'], truth[key])
            estimates = np.array([record['xyz'][method] for method in METHODS])
            err = np.linalg.norm(estimates - truth[key], axis=1)
            require(np.isfinite(err).all(), 'Invalid error')
            np.testing.assert_allclose(err, [record['errors'][k] for k in METHODS], rtol=0, atol=1e-11)
            errors[stamp] = err * 100

        samples[split], times[split] = errors, set(time_stamps.values())
        if split != 'test':
            refs[split] = json.loads(read(f'results/{split}_summary.json'))['methods']
    require(len(set(seeds.values())) == len(panel), 'Duplicate scene seed')
    return samples, times, refs


def scores(data, keys, scenes):
    by_scene = {scene: [] for scene in scenes}
    for key in sorted(keys):
        by_scene[key[0]].append(data[key])
    v, d, e = np.array([np.mean(by_scene[s], axis=0) for s in scenes]).T
    return np.column_stack([v, d, e, d-v, e-v])


def indices(scenes):
    family = np.array([s.rsplit('_', 1)[0] for s in scenes])
    rng = np.random.default_rng(161226)
    return np.hstack([rng.choice(np.flatnonzero(family == f), size=(10000, int(sum(family == f))))
                      for f in sorted(set(family))])


def summarize(split, subset, keys, available_times, data, ref=None):
    scenes = sorted({scene for scene, _ in keys})
    draws = indices(scenes)
    row = dict(condition=split, subset=subset, available_timestamps=available_times,
               detections=len(keys), scenes=len(scenes))
    result = []
    for condition in data:
        a = scores(condition, keys, scenes)
        result.append(a)
    values = result[0] if len(data) == 1 else result[0] - result[1]
    boot = values[draws].mean(axis=1)
    stats = np.vstack([values.mean(axis=0), np.percentile(boot, [2.5, 97.5], axis=0)]).T
    if ref:
        for i, name in enumerate(METHODS):
            np.testing.assert_allclose(stats[i], np.array(ref[name]['score'])*100, rtol=0, atol=1e-8)
            if i:
                np.testing.assert_allclose(stats[i+2], np.array(ref[name]['diff'])*100, rtol=0, atol=1e-8)
    for label, values in zip(LABELS, stats):
        for suffix, value in zip(('', '_lo', '_hi'), values):
            row[label+suffix] = f'{value:.8f}'
    return row


def table(root):
    samples, times, refs = load(root)
    nominal = samples['test']
    yield summarize('nominal', 'all', nominal.keys(), len(times['test']), [nominal])
    for split in ('yaw', 'scale'):
        change = samples[split]
        shared = nominal.keys() & change.keys()
        frames = len(times['test'] & times[split])
        require(len(shared) == {'yaw': 691, 'scale': 679}[split], 'Unexpected common count')
        yield summarize(split, 'all', change.keys(), len(times[split]), [change], refs[split])
        yield summarize(split, 'common', shared, frames, [change])
        yield summarize('nominal', 'common_'+split, shared, frames, [nominal])
        yield summarize(split+'_minus_nominal', 'common', shared, frames, [change, nominal])
        missing = change.keys() - nominal.keys()
        print(f'{split}: {len(missing)} additional detections, '
              f'maximum visible-parts error among them {max(change[k][0] for k in missing):.2f} cm')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Path to the pinned simulation checkout')
    parser.add_argument('--check', action='store_true', help='Check existing table without rewriting it')
    args = parser.parse_args()
    rows = list(table(args.root))
    destination = Path(__file__).with_suffix('.csv')
    if args.check:
        with destination.open(encoding='utf-8', newline='') as stream:
            reader = csv.DictReader(stream)
            require(reader.fieldnames == list(rows[0]), 'Column mismatch')
            for actual, expected in zip(reader, rows, strict=True):
                for k, v in expected.items():
                    if k in ('condition', 'subset'):
                        require(actual[k] == v, 'Subset mismatch')
                    else:
                        np.testing.assert_allclose(float(actual[k]), float(v), rtol=0, atol=1e-7)
    else:
        with destination.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    print(f'{len(rows)} rows {"checked" if args.check else "written"}')

