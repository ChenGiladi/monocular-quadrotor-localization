"""Compare an experimental estimator to the frozen observer on matched detections."""
import argparse
import math
from collections import defaultdict
from benchmark import ROOT, REF, read, check, write_csv, verify
from candidate import estimate
from depth import data
import numpy as np


def run(split):
    verify()
    rows=read(REF / f"{split}_rows.json")
    gate={r["key"] for r in rows}
    points={}
    for scene,i,rgb,K in data(split):
        key=f"{scene}.{i}"
        if key not in gate:
            continue
        v=estimate(rgb.copy(),K.copy())
        check(v is not None, f"No estimate for {key}. Compare on the full common gate.")
        v=np.asarray(v,dtype=float)
        check(v.shape==(3,) and np.isfinite(v).all(),f"Expected 3 finite coordinates at {key}")
        points[key]=v
    check(set(points)==gate,"Missing estimates")
    scores=[]
    by_scene=defaultdict(list)
    for row in rows:
        k=row["key"]
        point=points[k]
        e=math.dist(point,row["gt"])
        baseline=row["errors"]["support"]
        by_scene[row["scene"]].append((e,baseline))
        scores.append(dict(split=split,key=k,scene=row["scene"],clipped=int(row["clip"]),
                           x_m=point[0],y_m=point[1],z_m=point[2],candidate_m=e,support_m=baseline))
    out=ROOT/"outputs"/"candidate"
    out.mkdir(exist_ok=True,parents=True)
    write_csv(out/(split+".csv"),scores)
    means=np.stack([np.mean(g,axis=0) for g in by_scene.values()]).mean(axis=0)*100
    print(f"{split} | {len(scores)} detections | {len(by_scene)} observed scenes")
    delta=means[0]-means[1]
    print(f"candidate {means[0]:.4f} cm | support {means[1]:.4f} cm | change {0 if abs(delta)<5e-5 else delta:+.4f} cm")
    print("Saved",out.relative_to(ROOT)/(split+".csv"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=("dev","test","yaw","scale","replica"),nargs="?",default="dev")
    run(p.parse_args().split)
