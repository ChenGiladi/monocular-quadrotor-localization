"""Inspect grouping, temporal proximity and background reuse independently of predictions."""
import argparse
import json
import tarfile
from itertools import combinations

import cv2
import numpy as np
import pandas as pd

from prepare import BASE, RAW, ARCHIVE, ROOT, PANELS, si

KEY = ['air','seq','idx']
FLIGHT = KEY[:2]


def read(name):
    return pd.read_csv(ROOT/name)


def keys(d, columns=FLIGHT):
    return set(d[columns].itertuples(index=False, name=None))


def split():
    """Group by nominal session number in both airframes. No outcome data used."""
    new = pd.read_csv(BASE/'manifest.csv')
    sample = pd.read_csv(BASE/'trial.csv')
    assert keys(new, KEY) == keys(sample[sample.fraction < 1], KEY)
    assert len(new) == len(keys(new, KEY)) == 160
    old = read('ends/first.csv.gz')
    tune = pd.concat([read(f'ends/{k}.csv.gz') for k in ['more','later']])
    assert keys(old) == keys(new) and not keys(old, KEY) & keys(new, KEY)
    assert not keys(tune) & keys(new)
    assert len(keys(tune)) == 46 and len(keys(tune, KEY)) == 641
    assert len(keys(old)) == 8 and len(keys(old, KEY)) == 244
    donors = pd.concat([read('rgb/train_manifest.csv'), read('height/mavfresh/donors.csv')])
    assert not keys(donors) & (keys(tune) | keys(new))
    assert len(donors) == 54
    batches = []
    for group, d in [('adapt',tune), ('test_prior',old), ('test_new',new)]:
        g = d.groupby(FLIGHT).idx.nunique().rename('originals').reset_index()
        g['panel'] = group
        batches.append(g)
    table = pd.concat(batches,ignore_index=True)
    table['session'] = table.seq.str[:2]
    for ses, n_train, n_img, n_test in [('01',30,431,40), ('02',25,344,40), ('03',37,507,80)]:
        fits = (table.panel == 'adapt') & (table.session != ses)
        tests = (table.panel != 'adapt') & (table.session == ses)
        table[f'fold_{ses}'] = np.select([fits,tests],['fit','test'],default='omit')
        assert fits.sum() == n_train and table[fits].originals.sum() == n_img
        assert table[tests & (table.panel == 'test_new')].originals.sum() == n_test
        assert not keys(table[fits]) & keys(table[tests])
        print('Session', ses, 'adaptation flights/images', n_train, n_img, 'test flights/images', n_test//20, n_test)
    table.to_csv(BASE/'folds.csv',index=False)


def temporal():
    """Measure time between each selected frame and its nearest earlier-panel RGB."""
    new = pd.read_csv(BASE/'verified.csv')
    earlier = pd.concat([read(k)[KEY] for k in PANELS]).drop_duplicates()
    lookup = {}
    with tarfile.open(ARCHIVE) as f:
        for air in ['phantom4','mavic2']:
            for v in json.load(f.extractfile(f'data/{air}_test/test.json')).values():
                lookup[air, v['orig_session']+'/'+v['orig_sequence']] = np.array(v['t'])
    delta = []
    for (air,seq), group in new.groupby(FLIGHT):
        t = lookup[air,seq]
        prior = earlier[(earlier.air == air) & (earlier.seq == seq)].idx.to_numpy()
        current = group.idx.to_numpy()
        nearest = abs(t[current,None] - t[prior][None,:]).min(axis=1)
        assert min(nearest) > 0
        delta.extend(nearest)
    print('Nearest prior frame in seconds, minimum/median/maximum', np.percentile(delta,[0,50,100]),
          'below 0.1 s',sum(np.array(delta)<0.1))
    times = []
    for r in new.itertuples():
        path = (RAW/r.air/'labels'/r.file).with_suffix('.txt')
        assert si.sha(path.read_bytes()) == r.label_sha
        times.append(int(path.read_text().split()[8]))
    new['utc'] = pd.to_datetime(times,unit='ns',utc=True)
    print(new.groupby(FLIGHT).utc.agg(['min','max']).to_string())


def backgrounds():
    """Compare independent median plates. Nominal sessions can share the room and setup."""
    cv2.setNumThreads(1)
    images = {}
    for key in ['rgb/train_manifest.csv','height/mavfresh/donors.csv']:
        donors = read(key)
        folder = (ROOT/key).parent/'internal'
        for (air,ses),g in donors.groupby(['air',donors.seq.str[:2]]):
            assert len(g) == 9
            inputs = []
            for _,r in g.iterrows():
                f = folder/'raw'/air/'JPEGImages'/r.file
                assert si.sha(f.read_bytes()) == r.get('sha256',r.get('JPEGImages_sha256'))
                inputs.append(cv2.imread(str(f)))
            path = folder/f'bg_{air}_{ses}.png'
            assert np.array_equal(cv2.imread(str(path)),np.partition(np.stack(inputs),4,axis=0)[4])
            images[air,ses] = cv2.imread(str(path),0).astype(np.float32)
    assert len(images) == 6
    for air in ['phantom4','mavic2']:
        for a,b in combinations(['01','02','03'],2):
            x,y = images[air,a],images[air,b]
            shift, response = cv2.phaseCorrelate(x,y)
            print(air, a, b, 'mean absolute difference', np.mean(abs(x-y),dtype=np.float64),
                  'apparent shift in pixels', shift, 'response', response)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', action='store_true',help='Also rebuild donor plates and inspect pose times')
    opts = parser.parse_args()
    split()
    if opts.raw:
        temporal()
        backgrounds()

