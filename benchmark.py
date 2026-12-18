"""Reproduce 15 localization methods from RGB or rescore saved coordinates."""
import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REF = ROOT / "results"
SPLITS = ("test", "yaw", "scale", "replica", "dev")
SIZES = dict(smoke=4, train=64, dev=32, cal=48, test=128, yaw=32, scale=32, replica=160)
METHODS = ("support","depth","shadow_tree","enhanced","geometry","face_width",
           "shadow_height","box_censored","width","height","shadow_width",
           "box_body","box_outer","box_union","fitted_width")
THRESHOLD = 0.44

def read(p):
    return json.loads(p.read_bytes())

def check(condition, message):
    if not condition:
        raise ValueError(message)

def verify():
    files = (ROOT / "reference.sha256").read_text(encoding="ascii").splitlines()
    names = set()
    for line in files:
        h, name = line.split("  ", 1)
        p = ROOT / name
        check(p.resolve().is_relative_to(ROOT) and name not in names, name)
        names.add(name)
        check(hashlib.sha256(p.read_bytes()).hexdigest() == h, f"Checksum mismatch: {name}")
    expected = {p.relative_to(ROOT).as_posix() for d in ("data","features","results")
                for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix in (".npz",".json")}
    check(names == expected and len(names) == 542, "Reference inventory differs")
    for split, size in SIZES.items():
        folder = ROOT / "data" / split
        index = read(folder / "index.json")["records"]
        check({f.name for f in folder.glob("*.npz")} == set(index) and len(index)==size,
              f"Scene list differs for {split}")
    print(f"Integrity OK | {len(names)} reference files | {sum(SIZES.values())} episodes", flush=True)

def calculate(split, predictions):
    records = read(ROOT / "data" / split / "index.json")["records"]
    frames = {Path(n).stem:r[1] for n,r in records.items()}
    check(frames == read(predictions / (split + "_all.json")),f"Frame inventory: {split}")
    keys = set(read(ROOT / "features" / (split + ".json"))["values"])
    rows = read(predictions / (split + "_rows.json"))
    check(len(keys)==len(rows) and {r["key"] for r in rows}==keys, f"Detection keys: {split}")
    grouped = {k: defaultdict(list) for k in METHODS}
    for r in rows:
        scene, i = r["key"].rsplit(".", 1)
        check(scene==r["scene"] and 0<=int(i)<frames[scene], r["key"])
        check(len(r["gt"])==3 and set(r["xyz"])==set(METHODS), r["key"])
        for k in METHODS:
            x = r["xyz"][k]
            err = math.dist(x,r["gt"])
            check(math.isfinite(err) and math.isclose(err, r["errors"][k],abs_tol=1e-10),
                  f"Coordinate mismatch: {split} {r['key']} {k}")
            grouped[k][scene].append(err)
    means = {k:statistics.fmean(statistics.fmean(g) for g in gs.values()) for k,gs in grouped.items()}
    reference = read(REF / (split + "_summary.json"))["methods"]
    events = read(REF / "replication.json")["thresholds"]["0.44"] if split=="replica" else {}
    scores = []
    for k,gs in grouped.items():
        check(abs(means[k]-reference[k]["score"][0])<1e-7, f"Mean changed: {split} {k}")
        count = sum(d>THRESHOLD for g in gs.values() for d in g)
        if events:
            check(count==events[k]["events"], f"Event count changed: {k}")
        scores.append(dict(split=split, method=k, scenes=len(frames), observed=len(gs),
            frames=sum(frames.values()), detected=len(rows), mean_cm=round(means[k]*100,6),
            mean_over_support=round(means[k]/means["support"],6), above_44cm=count,
            pct_above_44cm=round(100*count/len(rows),6)))
    return scores

def timing():
    for session, path in [("A",REF),("B",REF/"repeat")]:
        records=read(path/"timing.json")
        reference=read(path/"latency_summary.json")["methods"]
        check(len(records)==125,"Timing scenes")
        for method in reference:
            trials=[r["ms"][method] for r in records.values()]
            check(all(len(t)==3 and min(t)>0 for t in trials),"Timing trials")
            median=statistics.median(statistics.median(t) for t in trials)
            check(abs(median-reference[method]["score"][0])<1e-8,"Timing mismatch")
            yield dict(session=session, method=method, images=len(records),
                       recorded_median_ms=round(median,6))

def write_csv(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def refit(out):
    if not __debug__:
        raise ValueError("Use Python without -O so input checks remain enabled.")
    for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
        os.environ[key]="1"
    import evaluation as ev
    import calibration
    import replication
    ev.OUT=out
    ev.cv2.setNumThreads(1)
    train,_=ev.extract("train")
    model=ev.fit(train)
    print("Training detections",len(train),flush=True)
    for s in SPLITS:
        rows,counts=ev.extract(s)
        ev.infer(rows,model)
        ev.positions(s,rows,counts)
        ev.aggregate(s)
    calibration.apply(out)
    replication.report(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",nargs="?",choices=("score","refit","verify"),default="score")
    args=parser.parse_args()
    verify()
    if args.mode=="verify":
        return
    out=ROOT/"outputs"/args.mode
    out.mkdir(parents=True,exist_ok=True)
    source=REF
    if args.mode=="refit":
        refit(out)
        source=out
    scores=[r for s in SPLITS for r in calculate(s,source)]
    times=list(timing())
    write_csv(out/"benchmarks.csv",scores)
    write_csv(out/"recorded_latency.csv",times)
    print("\nNominal test | scene-balanced 3D error | lower is better")
    for r in sorted(scores[:len(METHODS)],key=lambda x:x["mean_cm"]):
        print(f"{r['method']:17} {r['mean_cm']:8.2f} cm  {r['mean_over_support']:7.2f} x")
    print("\nFollow-up | errors strictly above 44 cm")
    for r in scores:
        if r["split"]=="replica" and r["method"] in ("support","depth","shadow_height"):
            print(f"{r['method']:17} {r['above_44cm']:4}/{r['detected']}  {r['pct_above_44cm']:.2f}%")
    print(f"\nPASS | {len(scores)} scores | 2 saved timing sessions | {out.relative_to(ROOT)}")

if __name__=="__main__":
    try:
        main()
    except (OSError, KeyError, ImportError, ValueError, AssertionError) as exc:
        sys.exit(f"STOP: {exc}. Check the extraction, reference files and setup in the guide.")
