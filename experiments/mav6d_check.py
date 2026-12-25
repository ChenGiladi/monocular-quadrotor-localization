"""Audit local MAV6D data. Reference annotations are checks, never estimator inputs."""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from geometry.observer import _bright, _component, shadow_mask

# WindyLab MAV6D, Phantom 4, numerical calibration in the dataset's util.py.
# Check the projection against each image's own nine labels before using this model.
K = np.array([[1979.4, 0, 976.8189], [0, 1979.1, 533.9717], [0, 0, 1.]])
D = np.array([-.2306, .1497, -.00089582, -.00086321, -.0522086113480487])
CAMERA = np.array([
    [.6685859, -.74342, .01787715, -.3814142759180792],
    [.01558769, -.01002444, -.99982825, 1.604836888783723],
    [.74347153, .66874974, .004886, 3.035574156448842]])
# Label boxes in the tracking frames (meters), not measurements of the airframe.
# See README, including the independent source for the Mavic 2 box.
LIMITS = {
    'phantom4': ((-.18, .16), (-.16, .18), (-.17, .06)),
    'mavic2': ((-.22503, .05875), (-.16151, .17152), (-.10, .02)),
}


def projected_box(state, vehicle):
    corners = np.array(list(itertools.product(*LIMITS[vehicle])))
    model = np.vstack((corners.mean(0), corners))
    world = Rotation.from_quat(state[12:16]).apply(model) + state[9:12]
    camera = world @ CAMERA[:, :3].T + CAMERA[:, 3]
    if np.any(camera[:, 2] <= 0):
        raise ValueError('check camera frame and pose convention')
    return cv2.projectPoints(camera, np.zeros(3), np.zeros(3), K, D)[0].reshape(9, 2), camera[0]


def image_id(line):
    # Released split lists can contain the author's absolute directory prefix.
    parts = PurePosixPath(line.strip().replace('\\', '/')).parts
    if 'JPEGImages' not in parts:
        raise ValueError('split row lacks JPEGImages')
    suffix = parts[parts.index('JPEGImages') + 1:]
    if not suffix or '..' in suffix or any(':' in part for part in suffix):
        raise ValueError('invalid relative image path')
    return Path(*suffix)


def load_image(path, flag):
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if im is None:
        raise ValueError(f'cannot decode {path.name}')
    return im


def inspect(folder, key, vehicle):
    rgb = cv2.cvtColor(load_image(folder/'JPEGImages'/key, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    # Freeze predictions before consulting reference values.
    masks = _component(_bright(rgb)), shadow_mask(rgb)
    label = key.with_suffix('.txt')
    state = np.loadtxt(folder/'labels'/label)
    obj = np.loadtxt(folder/'labels_yolo6d'/label)
    if state.shape != (16,) or obj.shape != (21,) or not np.isfinite(np.r_[state,obj]).all():
        raise ValueError('expected one 16-value pose and one 21-value projected box')
    if min(np.linalg.norm(state[4:8]), np.linalg.norm(state[12:16])) < 1e-8:
        raise ValueError('invalid orientation')
    pixels = obj[1:19].reshape(9, 2) * [w, h]
    outside = ((pixels[1:] < 0) | (pixels[1:] >= [w, h])).any(axis=1)
    hull = cv2.convexHull(np.rint(pixels[1:]).astype(np.int32))
    region = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), hull, 1).astype(bool)
    supplied = load_image(folder/'mask'/key, cv2.IMREAD_GRAYSCALE) >= 128
    if supplied.shape != region.shape:
        raise ValueError('mask/image size mismatch')
    union = (region | supplied).sum()
    result = dict(outside_corners=int(outside.sum()),
                  hull_mask_iou=float((region & supplied).sum()/union) if union else '',
                  bright_gate=int(masks[0].any()), bright_overlap=int((region & masks[0]).any()),
                  recovered_overlap=int((region & masks[1]).any()),
                  projection_max_px='', projection_check='no_model')
    if (w, h) != (1920, 1080):
        raise ValueError('expected original 1920x1080 images')
    projected, center = projected_box(state, vehicle)
    err = np.linalg.norm(projected-pixels, axis=1).max()
    result.update(projection_max_px=float(err), projection_check='consistent' if err < .1 else 'review')
    if err < .1:
        result.update(zip(['box_center_x_m', 'box_center_y_m', 'box_center_z_m'], center))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path, help='local phantom4 or mavic2 directory')
    p.add_argument('--split', choices=['train', 'test'], default='test')
    p.add_argument('--limit', type=int, help='check first N entries only')
    a = p.parse_args()
    folder = a.folder.resolve()
    vehicle = folder.name.lower()
    if vehicle not in ('phantom4', 'mavic2') or (a.limit is not None and a.limit < 1):
        p.error('Use a phantom4 or mavic2 directory and a positive limit.')
    lines = (folder/(a.split+'.txt')).read_text(encoding='utf-8-sig').splitlines()
    keys = [image_id(s) for s in lines if s.strip()]
    if not keys or len(keys) != len(set(keys)):
        p.error('empty list or duplicate image identifiers')
    rows = []
    for key in keys[:a.limit]:
        row = dict(image=key.as_posix(), status='ok')
        try:
            row.update(inspect(folder, key, vehicle))
        except (ValueError, OSError, cv2.error) as exc:
            row.update(status=type(exc).__name__)
        rows.append(row)
    out = REPO/'outputs'/'mav6d'/vehicle/(a.split + (f'_first_{a.limit}' if a.limit else ''))
    out.mkdir(parents=True, exist_ok=True)
    with (out/'frames.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    ok = [r for r in rows if r['status']=='ok']
    summary = dict(vehicle=vehicle, split=a.split, listed=len(keys), requested=len(rows), checked=len(ok),
                   failed=len(rows)-len(ok), with_outside_corner=sum(r['outside_corners']>0 for r in ok),
                   bright_overlap=sum(r['bright_overlap'] for r in ok),
                   recovered_overlap=sum(r['recovered_overlap'] for r in ok),
                   projection_checked=sum(r['projection_check']!='no_model' for r in ok),
                   projection_review=sum(r['projection_check']=='review' for r in ok))
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    print(summary, '\nSee', out.relative_to(REPO))
    if summary['failed'] or summary['projection_review']:
        sys.exit('Check missing files, label format, and camera model before analysis.')


if __name__ == '__main__':
    main()
