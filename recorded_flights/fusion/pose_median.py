"""Half-width constant-depth control using the matched acquisition-group folds.

Run after matched/features.py, matched/train.py and matched/score.py. Only
cached corner data, fold-specific parameters and measurement tables are read.
The median is axial depth in metres. The reported errors are 3-D distances
in centimetres with equal weights for flights, then originals and directions.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'matched'))
from train import AIRS, GROUPS, F, ID, K, O, read
from geometry import adapt, centers
from summary import contrast, complete
from learn import read as silhouette_data


def calibration(test):
    rows = pd.concat([silhouette_data(group) for group in GROUPS], ignore_index=True)
    data = rows.loc[rows.fraction == 1, ID + ['ref_z']].copy()
    assert len(data) == 641 and not data.duplicated(ID).any()
    assert data.groupby(F).ngroups == 46 and (data.ref_z > 0).all()
    assert not set(map(tuple, data[F].values)).intersection(map(tuple, test[F].values))
    limits = {}
    for fold, counts in [('01', (30, 431)), ('02', (25, 344)), ('03', (37, 507))]:
        fit = data[data.seq.str[:2] != fold]
        assert (fit.groupby(F).ngroups, len(fit)) == counts
        for air, g in fit.groupby('air'):
            limits[air, fold] = np.percentile(g.ref_z, [5, 50, 95])
            if ((test.air == air) & (test.fold == fold)).any():
                print(air, 'omitted', fold, 'fit flights', g.seq.nunique(),
                      'intact originals', len(g), 'median m', limits[air, fold][1])
    return limits


def measure(data, limits):
    parts = []
    for air in AIRS:
        cells, features, corners, _ = read(air, ['session'])
        for fold, group in cells.groupby(cells.seq.str[:2]):
            lo, median, hi = limits[air, fold]
            refined = adapt(air, fold, group, features, corners)
            half = group[group.fraction == .5]
            block = half[K].merge(data, on=K, validate='one_to_one', sort=False)
            assert block[K].equals(half[K].reset_index(drop=True))
            assert (block.fold == fold).all()
            reference = half[['ref_x', 'ref_y', 'ref_z']].to_numpy()
            for name, uv in [('raw', corners), ('trained', refined)]:
                position = centers(air, uv[half.index])
                z = position[:, 2].copy()
                np.testing.assert_allclose(z, block[name + '_z'], atol=1e-6, rtol=0)
                position[z <= 0] = np.nan
                ray = position / position[:, [2]]
                error = lambda point: 100 * np.linalg.norm(point - reference, axis=1)
                np.testing.assert_allclose(error(position), block[name], atol=1e-4, rtol=0)
                clip = np.clip(z, lo, hi)
                np.testing.assert_allclose(error(ray * clip[:, None]), block[name + '_cap'],
                                           atol=1e-4, rtol=0)
                block[name + '_median'] = error(ray * median)
            parts.append(block)
    return pd.concat(parts, ignore_index=True)


def run():
    data = pd.read_csv(O / 'measurements.csv.gz', dtype={'fold': str})
    data = data[(data.group == 'session') & (data.fit == 'omit') & (data.fraction == .5)]
    assert len(data) == 320 and data.groupby(ID).ngroups == 160 and not data.duplicated(K).any()
    assert set(data.keep) == {'left', 'right'} and (data.fold == data.seq.str[:2]).all()
    assert set(data.fold) == {'01', '02', '03'}
    block = measure(data, calibration(data))
    assert len(block) == len(data) and not block.duplicated(K).any()
    keys = ['raw', 'raw_cap', 'trained', 'trained_cap', 'sil',
            'raw_floor', 'trained_floor', 'sil_floor']
    n0, baseline = complete(data, keys)
    n, means = complete(block, keys + ['raw_median', 'trained_median'])
    assert n0 == n == 157 and len(means) == 8
    pd.testing.assert_frame_equal(means[keys], baseline)
    labels = {'raw': 'original', 'trained': 'adapted', 'sil': 'silhouette',
              'raw_cap': 'original_clip', 'trained_cap': 'adapted_clip',
              'raw_median': 'original_median', 'trained_median': 'adapted_median'}
    means = means.rename(columns=labels)
    comparisons = [
        ('original', 'original_median'), ('adapted', 'adapted_median'),
        ('original_clip', 'original_median'), ('adapted_clip', 'adapted_median'),
        ('adapted_median', 'original_median'), ('adapted', 'original_median'),
        ('adapted_clip', 'original_median'), ('silhouette', 'original_median'),
        ('silhouette', 'adapted_median'), ('adapted', 'original')]
    rows = []
    for method, control in comparisons:
        x, y = means[method], means[control]
        rows.append(dict(panel='session', fit='omit', width=.5, flights=len(means),
                         originals=n, views=2*n, method=method, control=control,
                         mean_cm=x.mean(), control_cm=y.mean(), **contrast(x-y)))
    results = pd.DataFrame(rows).rename(columns={k: k + '_cm' for k in
                               ('diff', 'lo', 'hi', 'min_loo', 'max_loo')})
    print(results.round(4).to_string(index=False))
    dest = HERE / 'results'
    dest.mkdir(exist_ok=True)
    results.to_csv(dest / 'pose_median.csv', index=False, float_format='%.10f')


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        run()
