"""Replay the simulation diagnostics and real-video detector check."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from paths import REPO, OUTPUT

REFERENCE = REPO / 'benchmarks' / 'visibility'


def compare(got, expected, field):
    if isinstance(expected, dict):
        if got.keys() != expected.keys():
            raise ValueError(f"Keys changed in {field}")
        for k, v in expected.items():
            compare(got[k], v, f"{field}/{k}")
    elif isinstance(expected, list):
        for i, (a, b) in enumerate(zip(got, expected, strict=True)):
            compare(a, b, f"{field}/{i}")
    elif isinstance(expected, float):
        if not math.isclose(got, expected, rel_tol=1e-8, abs_tol=1e-7):
            raise ValueError(f"{field}: {got} vs reference {expected}")
    elif got != expected:
        raise ValueError(f"{field}: {got} vs reference {expected}")


def checked(filename):
    got = json.loads((OUTPUT / filename).read_bytes())
    if filename == 'gate.json':
        print('OpenCV:', got['version'], 'reference: 4.13.0')
        counts = [got[k] for k in ('n', 'gates', 'overlaps', 'recovered_overlaps')]
        compare(counts, [1514, 1514, 2, 8], 'flight')
        # Match the per-frame output of the original analysis, independent of line endings.
        raw = (OUTPUT / 'gate.csv').read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != 'afaa06cbf999f444282f078750dbfa244643b01cec336554a2ea2ac407fceabe':
            raise ValueError('Frame counts changed. Check the local video decoder.')
        return got
    ref = json.loads((REFERENCE / filename).read_bytes())
    compare(got, ref, filename)
    return got


def run(module, *args):
    print('Running', module, flush=True)
    subprocess.run([sys.executable, '-B', str(REPO / 'experiments' / (module + '.py')), *args],
                   cwd=REPO, check=True, stdout=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', nargs='?', choices=('all', 'simulation', 'flight', 'figures'), default='simulation')
    parser.add_argument('--field', type=Path, help='External folder with R02_D1.mp4 and detector.csv')
    args = parser.parse_args()
    task = args.task
    if task in ('all','flight') and args.field is None:
        parser.error('Supply --field with the path to the lab field directory.')
    if args.field is not None:
        field = args.field.resolve()
        if not all((field / name).is_file() for name in ['R02_D1.mp4', 'detector.csv']):
            parser.error('Check --field. Expected R02_D1.mp4 and detector.csv.')
    if task == 'figures':
        if not all((OUTPUT / (k+'_clip.json')).is_file() for k in ('test', 'replica')):
            parser.error('Run the simulation task first.')
        run('plot')
        if args.field is not None:
            run('field_figure', str(field))
        print('See outputs/research/ for the generated PDF figures.')
        return
    report = ['# Reproduction results', '']
    if task in ('all', 'simulation'):
        subprocess.run([sys.executable, '-B', 'benchmark.py', 'verify'], cwd=REPO, check=True)
        for step in ('bearings', 'paired', 'clip'):
            run(step)
        b, paired = checked('bearings.json'), checked('paired.json')
        report += ['## Simulated position errors', '',
                   'The ray floor is the distance from the true center to a fixed line of sight.',
                   'The gap is the floor minus the error of visible parts, on the same detections.',
                   'All errors average the frames of each scene, then weight observed scenes equally.', '']
        for split in ['test','replica']:
            x = checked(split+'_clip.json')
            y = paired[split]
            floor = b[split]['mean_cm']['median_ray']
            lo, hi = y['intervals_cm'][0]
            report += [f"### {split}", '',
                       f"Original floor {floor:.2f} cm. Gap {y['mean_cm'][0]:.2f} cm "
                       f"[{lo:.2f}, {hi:.2f}] across {y['scenes']} observed scenes.",
                       f"Clipping retained {x['paired_frames']}/{x['source_frames']} eligible frames at all four levels "
                       f"({x['paired_scenes']} scenes).", '',
                       '| Span kept | Detected | Parts (cm) | Front (cm) | Censored (cm) | Censored minus parts, cm [95% CI] |',
                       '|---:|---:|---:|---:|---:|---:|']
            for i, level in enumerate(x['levels']):
                a, f, c = [x['cm'][k][i][0] for k in ['support','face_width','box_censored']]
                gap, lo, hi = x['box_gap'][i]
                report.append(f"| {level}% | {x['detected'][i]} | {a:.2f} | {f:.2f} | {c:.2f} | "
                              f"{gap:.2f} [{lo:.2f}, {hi:.2f}] |")
            report.append('')
        report += ['Positive gaps favor visible parts. Pointwise intervals resample scenes within motion families.',
                   'An interval containing zero leaves the direction of the difference unresolved.', '']
    if task in ('all','flight'):
        run('gate', str(field))
        g = checked('gate.json')
        report += ['## DPJAIT recorded flight R02_D1', '',
                   f"Bright overlap: {g['overlaps']}/{g['n']}. Recovered overlap: {g['recovered_overlaps']}/{g['n']}.",
                   'Overlap means at least one selected pixel in the supplied YOLOv5 detection.',
                   'This checks agreement with another detector. No physical center error is measured.', '']
    path = OUTPUT / ('report.md' if task == 'all' else task + '.md')
    path.write_text('\n'.join(report)+'\n', encoding='utf-8')
    print('PASS |', task, '|', path.relative_to(REPO))


if __name__ == '__main__':
    main()
