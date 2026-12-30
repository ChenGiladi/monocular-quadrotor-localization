"""Scene-paired simulation decomposition from the d764fa6 simulation release."""
from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import math
import sys

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(SOURCE))
import evaluation as original
from geometry.observer import predict, shadow_mask, _component, _bright
from diagnostics.visibility.diagnose import extent

cv2.setNumThreads(1)
LEVELS = (100, 75, 50, 25)
CHANNELS = ('ray', 'abs_along', 'position')
SHAPES = ('support', 'box_censored', 'face_width', 'shadow_height', 'box_union',
          'box_outer', 'box_body', 'shadow_width', 'width', 'height')
LEARNED = ('geometry', 'shadow_tree', 'fitted_width')
METHODS = ('bright_floor',) + SHAPES + LEARNED
CASES = {'test': (1282, 1282, 1281, 1232, 1232, 90),
         'replica': (1665, 1665, 1664, 1633, 1633, 120)}
IND = [1, 2, 3, 4, 5, 6, 8]
HASHES = {p: h for h, p in (line.split('  ', 1) for line in
           (SOURCE/'reference.sha256').read_text().splitlines())}


def checked(path):
    data = (SOURCE/path).read_bytes()
    assert hashlib.sha256(data).hexdigest() == HASHES[path], path
    return json.loads(data)


def features(image, K):
    # Only geometric columns are used. The two discarded depth slots are placeholders.
    mask = _component(_bright(image))
    bright, ray = original.mask_features(mask, K, (0., 0.))
    shadow, _ = original.mask_features(shadow_mask(image), K, (0., 0.))
    width = np.ptp(np.nonzero(mask)[1]) + 1
    return bright[IND], np.r_[bright[IND], shadow[IND]], ray, K[0, 0] / width


def refit():
    checked('data/train/index.json')
    truth = original.truths('train')
    data = []
    for scene, idx, im, K in original.data('train'):
        if original.red_drone_mask(im).any():
            data.append((scene, truth[f'{scene}.{idx}'], *features(im, K)))
    counts = Counter(x[0] for x in data)
    assert len(data) == 1556 and len(counts) == 64
    _, gt, a, b, _, scale = map(np.array, zip(*data))
    weights = np.array([1/counts[x[0]] for x in data])
    z = np.log(np.clip(gt[:, 2], .15, 80.))
    return (original.tree().fit(a, z, sample_weight=weights),
            original.tree().fit(b, gt, sample_weight=weights),
            (weights * scale * gt[:, 2]).sum() / (weights * scale**2).sum())


def inside(p, R, K, image):
    if p[2] <= extent(R[:, 2]):
        return False
    for j, size in enumerate((image.shape[1], image.shape[0])):
        for d, pixel in ((-1, -.5), (1, size - .5)):
            n = np.eye(3)[j] - np.eye(3)[2] * (pixel - K[j, 2]) / K[j, j]
            if d*(p@n) + extent(R@n) > 0:
                return False
    return True


def apply_crop(im, K, span, left, right, remove_right):
    start, stop = 0, im.shape[1]
    if span < 100:
        keep = math.ceil((right - left + 1) * span / 100)
        if remove_right:
            stop = left + keep
        else:
            start = right + 1 - keep
    patch = im[:, start:stop]
    intrinsic = K.copy()
    intrinsic[0, 2] -= start
    pred = predict(patch, intrinsic)
    if pred is None:
        return None
    return np.array([pred[name] for name in SHAPES]), features(patch, intrinsic)


def paired_frames(split):
    index = checked(f'data/{split}/index.json')['records']
    rows = checked(f'results/{split}_rows.json')
    complete, active = [], np.zeros(4, dtype=int)
    previous = None
    for row in rows:
        scene, num = row['key'].rsplit('.', 1)
        i = int(num)
        if scene != previous:
            rel = f'data/{split}/{scene}.npz'
            path = SOURCE/rel
            assert hashlib.sha256(path.read_bytes()).hexdigest() == HASHES[rel] == index[path.name][2]
            with np.load(path) as src:
                assert src['angle'] == 0 and src['scale'] == 1
                ims, K, poses, truth = (src[k] for k in ('rgb', 'K', 'pose', 'truth'))
            previous = scene
        im, p = ims[i], truth[i]
        assert np.array_equal(p, row['gt'])
        if not inside(p, poses[i, :3, :3], K, im):
            continue
        cols = np.flatnonzero(shadow_mask(im).any(0))
        views = [apply_crop(im, K, z, int(cols[0]), int(cols[-1]), p[0] >= 0) for z in LEVELS]
        available = np.array([v is not None for v in views])
        active += available
        if available.all():
            complete.append((scene, row['xyz'], p, views))
    assert (*active, len(complete), len({x[0] for x in complete})) == CASES[split]
    print(split, 'retained', active, 'paired', len(complete), flush=True)
    return complete


def decompose(p, predictions):
    # Unit vector of each predicted position, including the bright median oracle.
    radii = np.linalg.norm(predictions, axis=-1)
    assert (radii > 0).all() and (predictions[..., 2] > 0).all()
    unit = predictions / radii[..., None]
    projected = (unit * p).sum(axis=-1)
    assert (projected > 0).all()
    ray = np.linalg.norm(np.cross(p, unit), axis=-1)
    along = np.abs(radii - projected)
    full = np.linalg.norm(predictions - p, axis=-1)
    assert np.allclose(ray**2 + along**2, full**2, atol=1e-12, rtol=1e-12)
    assert along[:, 0].max() < 1e-11
    along[:, 0] = 0.
    return 100*np.stack((ray, along, full), axis=-1)


def evaluate(samples, models):
    scenes, original_xyz, points, views = zip(*samples)
    rows, inputs = zip(*(v for case in views for v in case))
    a, b, ray, scale = map(np.array, zip(*inputs))
    t1, t2, width = models
    geometry = ray * np.exp(np.clip(t1.predict(a), np.log(.15), np.log(80.)))[:, None]
    direct = t2.predict(b)
    fitted = ray * (width*scale)[:, None]
    p = np.repeat(points, len(LEVELS), axis=0)
    nearest = ray * ((ray*p).sum(1)/(ray*ray).sum(1))[:, None]
    predictions = np.concatenate([nearest[:, None], np.stack(rows),
                                   np.stack([geometry, direct, fitted], axis=1)], axis=1)
    expected = np.array([[r[k] for k in SHAPES + LEARNED] for r in original_xyz])
    gap = np.abs(predictions[::len(LEVELS), 1:] - expected).max(axis=(0, 2))
    print('max intact differences in m', dict(zip(SHAPES+LEARNED, gap.tolist())), flush=True)
    assert gap.max() < 1e-7
    cm = decompose(p[:, None], predictions)
    assert np.allclose(cm[:, 0, 0], cm[:, METHODS.index('geometry'), 0])
    return np.array(scenes), cm.reshape(len(samples), len(LEVELS), len(METHODS), 3)


def summarize(split, ids, cm):
    scenes = np.unique(ids)
    family = np.array([s.rsplit('_', 1)[0] for s in scenes])
    scene_means = np.stack([cm[ids == s].mean(axis=0) for s in scenes])
    rng = np.random.default_rng(25904)
    groups = [np.flatnonzero(family == fam) for fam in np.unique(family)]
    draws = np.column_stack([rng.choice(g, (10000, len(g))) for g in groups])
    # Equal weight per observed scene. Reuse each whole-scene draw across all methods and levels.
    counts = np.stack([np.bincount(d, minlength=len(scenes)) for d in draws])
    means = scene_means.mean(axis=0)
    estimates = (counts @ scene_means.reshape(len(scenes), -1)/len(scenes)).reshape(-1, *means.shape)
    bounds = np.percentile(estimates, (2.5, 97.5), axis=0)
    shifts = means - means[0]
    change_ci = np.percentile(estimates - estimates[:, :1], (2.5, 97.5), axis=0)
    support = [METHODS.index('support')]
    gap = means - means[:, support]
    diff_ci = np.percentile(estimates - estimates[:, :, support], (2.5, 97.5), axis=0)
    for j, method in enumerate(METHODS):
        for i, span in enumerate(LEVELS):
            r = dict(split=split, frames=len(ids), scenes=len(scenes), estimator=method, span_pct=span)
            for k, channel in enumerate(CHANNELS):
                for name, values in (('mean', means), ('low', bounds[0]), ('high', bounds[1]),
                                     ('change', shifts), ('change_low', change_ci[0]),
                                     ('change_high', change_ci[1])):
                    r[f'{channel}_{name}_cm'] = round(float(values[i, j, k]), 8)
            for k, channel in enumerate(CHANNELS):
                for name, values in (('gap', gap), ('gap_low', diff_ci[0]), ('gap_high', diff_ci[1])):
                    r[f'{channel}_{name}_cm'] = round(float(values[i, j, k]), 8)
            yield r


def main():
    models = refit()
    results = []
    for split in CASES:
        ids, cm = evaluate(paired_frames(split), models)
        results.extend(summarize(split, ids, cm))
    with (BASE/'crop_components.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print('rows', len(results))


if __name__ == '__main__':
    main()
