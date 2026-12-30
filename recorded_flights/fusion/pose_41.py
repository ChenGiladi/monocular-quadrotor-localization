"""In-training-split comparison of frozen YOLOv5-6D with silhouette estimates."""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

D = Path(__file__).resolve().parent
R = D.parent
G = R / "gate"
F = ["air", "seq"]
ID = F + ["idx"]
KEY = ID + ["fraction", "keep"]
AIRS = ["mavic2", "phantom4"]
PLAN = [(1., "both")] + [(w, s) for w in (.75, .50, .25) for s in ("left", "right")]
MODEL_SHA = "5c26e016e9822b5dbcefb485dc9e913833ba249900f2f7dedb85bc1774ef4bf2"
MODEL_LF_SHA = "e689f9fac7b2f0a48e6412239ce7c9061de270477861d129d7473766eda2ea98"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def panel():
    import pandas as pd
    d = pd.read_csv(G / "measured.csv.gz")
    assert not d.duplicated(KEY).any()
    full = d[(d.groupby(ID).idx.transform("size") == 7) &
             (d.groupby(ID).returned.transform("sum") == 7)]
    fit = full[(full.role == "fit") & (full.fraction == 1.)]
    test = full[full.role == "test"]
    assert len(fit) == 641 and fit.groupby(F).ngroups == 46
    assert len(test) == 3157 and test.groupby(ID).ngroups == 451 and test.groupby(F).ngroups == 41
    assert set(map(tuple, fit[F].values)).isdisjoint(map(tuple, test[F].values))
    assert set(map(tuple, test[["fraction", "keep"]].values)) == set(PLAN)
    orig = test[test.fraction == 1.]
    assert orig.uniform.all() and orig.clear.all() and not orig.cross.any()
    files = pd.read_csv(G / "mav/manifest.csv")[ID + ["file", "sha256"]]
    orig = orig.merge(files, on=ID, validate="one_to_one").sort_values(ID).reset_index(drop=True)
    assert len(orig) == orig.sha256.nunique() == 451
    return fit, test, orig


def plan(orig):
    rows = []
    for row in orig.itertuples():
        w = int(row.w)
        x = round(row.u - (w - 1) / 2)
        assert x + (w - 1) / 2 == row.u and 0 < x < x + w < 1920
        bounds = []
        for fraction, side in PLAN:
            m = math.ceil(fraction * w)
            bounds.append([x + w - m if side == "right" else 0,
                           x + m if side == "left" else 1920])
        rows.append(dict(air=row.air, sha=row.sha256, bounds=bounds))
    return json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()


def prepare(cache):
    _, _, orig = panel()
    for air, part in orig.groupby("air"):
        split = R / "rgb/internal/raw" / air / "train.txt"
        names = {line.strip().split("JPEGImages/")[-1] for line in split.read_text().splitlines()}
        assert set(part.file) <= names
    cache.mkdir(exist_ok=True, parents=True)
    path = cache / "inputs.zip"
    with ZipFile(path, "x") as archive:
        archive.writestr("rows.json", plan(orig))
        for i, r in enumerate(orig.itertuples()):
            fn = G / "mav/internal/raw" / r.air / "JPEGImages" / r.file
            buf = fn.read_bytes()
            assert hashlib.sha256(buf).hexdigest() == r.sha256
            archive.writestr(f"{i}.jpg", buf)
    print(len(orig), "verified JPEGs", path.stat().st_size, "bytes", sha(path), flush=True)


def detections(archive, rows, air):
    import cv2
    for i, r in enumerate(rows):
        if r["air"] != air:
            continue
        buf = archive.read(f"{i}.jpg")
        assert hashlib.sha256(buf).hexdigest() == r["sha"]
        image = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
        assert image.shape == (1080, 1920, 3) and len(r["bounds"]) == 7
        for j, (lo, hi) in enumerate(r["bounds"]):
            frame = np.full_like(image, 114)
            frame[:, lo:hi] = image[:, lo:hi]
            im = np.full((640, 640, 3), 114, np.uint8)
            im[140:500] = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_LINEAR)[:, :, ::-1]
            yield 7 * i + j, im


def infer(cache, adapter, device):
    import cv2
    import torch
    from itertools import islice
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(min(1., 3900 * 2**20 / torch.cuda.get_device_properties(0).total_memory))
    version = {"torch": str(torch.__version__), "opencv": cv2.__version__, "numpy": np.__version__,
               "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    print(version, flush=True)
    # An equivalent checkout may use CRLF or LF for the adapter.
    normalized = adapter.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(normalized).hexdigest() != MODEL_LF_SHA:
        raise ValueError("Unexpected detector adapter")
    spec = importlib.util.spec_from_file_location("pose41_network", adapter)
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    out = cache / "corners.npz"
    if out.exists():
        raise FileExistsError(out)
    points = np.full((3157, 8, 2), np.nan, dtype=np.float32)
    scores = np.full(len(points), np.nan)
    with torch.inference_mode(), ZipFile(cache / "inputs.zip") as archive:
        plan_bytes = archive.read("rows.json")
        rows = json.loads(plan_bytes)
        assert len(rows) == 451 and len(archive.namelist()) == 452
        for air in AIRS:
            start = time.monotonic()
            model = network.detector(air, device)
            source = detections(archive, rows, air)
            n = 0
            while batch := list(islice(source, 4)):
                img = np.stack([p[1] for p in batch])
                x = torch.from_numpy(img).to(device).permute(0, 3, 1, 2).contiguous().float() / 255
                for (i, _), (corners, conf) in zip(batch, model(x), strict=True):
                    assert np.isnan(scores[i])
                    scores[i] = conf
                    if corners is not None:
                        points[i] = corners[1:]
                n += len(batch)
                if n == 4 or n % 280 == 0:
                    print(air, n, round(time.monotonic() - start, 2), flush=True)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            print(air, n, round(time.monotonic() - start, 2), "seconds", flush=True)
    assert np.isfinite(scores).all()
    assert np.array_equal(scores > .01, np.isfinite(points).all(axis=(1, 2)))
    with out.open("xb") as f:
        np.savez_compressed(f, points=points, confidence=scores,
                            plan_sha=hashlib.sha256(plan_bytes).hexdigest(),
                            adapter_sha=sha(adapter), adapter_lf_sha=MODEL_LF_SHA,
                            versions=json.dumps(version))
    print("Completed", len(scores), "detections", (scores > 0).sum(), "SHA256", sha(out), flush=True)


METHODS = ["original", "clipped", "shape", "selective"]


def measure(cache):
    import pandas as pd
    import cv2
    sys.path.insert(0, str(R / "matched"))
    from geometry import centers
    cv2.setNumThreads(1)
    fit, test, orig = panel()
    with np.load(cache / "corners.npz", allow_pickle=False) as packed:
        print(packed["versions"], "PnP OpenCV", cv2.__version__)
        assert packed["plan_sha"].item() == hashlib.sha256(plan(orig)).hexdigest()
        if "adapter_lf_sha" in packed:
            assert packed["adapter_lf_sha"].item() == MODEL_LF_SHA
        else:
            assert packed["adapter_sha"].item() == MODEL_SHA
        points = packed["points"]
        scores = packed["confidence"]
    assert points.shape == (3157, 8, 2) and scores.shape == (3157,)
    assert np.isfinite(scores).all()
    assert np.array_equal(scores > .01, np.isfinite(points).all(axis=(1, 2)))
    records = [(*r, *v) for r in orig[ID].itertuples(index=False, name=None) for v in PLAN]
    keys = pd.DataFrame(records, columns=KEY)
    d = keys.merge(test, on=KEY, validate="one_to_one", sort=False)
    effects = pd.read_csv(G / "internal/view_effects.csv.gz")
    d = d.merge(effects[KEY + ["always", "gate"]], on=KEY, validate="one_to_one", sort=False)
    assert keys.equals(d[KEY]) and d.returned.all()
    ref = d[["ref_x", "ref_y", "ref_z"]].to_numpy()
    cal = fit.groupby("air").ref_z.quantile([.05, .95]).unstack()
    print("5th and 95th percentiles of intact fitting depth (m)", cal, sep="\n")
    xyz = np.full((len(d), 3), np.nan)
    for air, block in d.groupby("air"):
        xyz[block.index] = centers(air, points[block.index])
    finite = np.isfinite(xyz).all(axis=1)
    d["status"] = np.select([scores == 0, ~finite, xyz[:, 2] <= 0],
                             ["miss", "failure", "behind"], default="returned")
    ok = d.status == "returned"
    assert not finite[scores == 0].any()
    xyz[~ok] = np.nan
    intact = d.fraction == 1
    check = d.loc[intact, ID].merge(pd.read_csv(G / "natural_test.csv.gz"),
                                    on=ID, validate="one_to_one", sort=False)
    assert check[ID].equals(d.loc[intact, ID].reset_index(drop=True))
    np.testing.assert_array_equal(check.n0, ok[intact])
    previous = check[["x0", "y0", "z0"]].to_numpy()
    diff = 100 * np.linalg.norm(xyz[intact] - previous, axis=1)
    print("Intact position differences vs earlier inference (cm), median, p95, max",
          np.nanpercentile(diff, [50, 95, 100]))
    low, high = cal.loc[d.air].to_numpy().T
    z = xyz[:, 2]
    capped = xyz * (np.clip(z, low, high) / z)[:, None]
    np.testing.assert_allclose(capped[ok, :2]/capped[ok, 2:3], xyz[ok, :2]/xyz[ok, 2:3])
    d["original"] = 100 * np.linalg.norm(xyz - ref, axis=1)
    d["clipped"] = 100 * np.linalg.norm(capped - ref, axis=1)
    np.testing.assert_allclose(100 * np.linalg.norm(previous - ref[intact], axis=1),
                               check.err0.to_numpy(), atol=1e-6, rtol=0, equal_nan=True)
    d = d.rename(columns={"always": "shape", "gate": "selective"})
    assert np.isfinite(d[["shape", "selective"]].to_numpy()).all()
    assert np.array_equal(ok, np.isfinite(d[["original", "clipped"]].to_numpy()).all(axis=1))
    print(d.groupby(["fraction", "status"]).size())
    return d[KEY + ["status"] + METHODS]


def flight_means(data, columns):
    sides = data.groupby(ID + ["fraction"])[columns].mean()
    return sides.groupby(ID).mean().groupby(F).mean()


def paired(row, means, a, b):
    key = f"{a}_minus_{b}"
    diff = (means[a] - means[b]).to_numpy()
    samples = np.random.default_rng(301226).choice(diff, (20000, len(diff))).mean(axis=1)
    row[key + "_cm"] = diff.mean()
    row[key + "_lo_cm"], row[key + "_hi_cm"] = np.percentile(samples, [2.5, 97.5])


def summarize(data):
    import pandas as pd
    assert len(data) == 3157 and data.groupby(ID).ngroups == 451 and data.groupby(F).ngroups == 41
    assert not data.duplicated(KEY).any()
    assert (data.groupby(ID).idx.size() == 7).all()
    assert np.array_equal(data.status == "returned", data[METHODS].notna().all(axis=1))
    reference = pd.read_csv(G / "results/mav.csv", dtype={"panel": str})
    reference = reference[(reference.group == "all") & (reference.base == "always")].set_index("panel")
    result = []
    for label, group in [("balanced", data)] + [
            (str(int(f * 100)), data[data.fraction == f]) for f in (1., .75, .5, .25)]:
        n = 7 if label == "balanced" else 1 if label == "100" else 2
        assert len(group) == n * 451
        all_means = flight_means(group, ["shape", "selective"])
        np.testing.assert_allclose(all_means.mean().to_numpy(),
            reference.loc[label, ["always", "gate"]].to_numpy(dtype=float), atol=1e-8, rtol=0)
        common = group[group.status == "returned"]
        pair = common[common.groupby(ID).idx.transform("size") == n]
        meta = dict(pose_split="training", panel=label, attempts=len(group),
                    attempted_originals=451, attempted_flights=41,
                    misses=int((group.status == "miss").sum()),
                    solve_failures=int((group.status == "failure").sum()),
                    behind=int((group.status == "behind").sum()),
                    returned=len(common), complete_originals=len(pair)//n)
        # All 451 originals contribute to the rates, including pose failures.
        outcomes = group[KEY].copy()
        for method in METHODS:
            outcomes[method + "_return"] = group[method].notna().astype(float)
            for threshold in (44, 50):
                name = method + "_within_" + str(threshold)
                outcomes[name] = (group[method] <= threshold).astype(float)
                meta[name + "_count"] = int(outcomes[name].sum())
                meta[name + "_pooled_pct"] = 100 * outcomes[name].mean()
        rate = flight_means(outcomes, [c for c in outcomes if c not in KEY])
        for col in rate:
            meta[col + "_pct"] = 100 * rate[col].mean()
        for coverage, g in [("complete", pair), ("available", common)]:
            if coverage == "complete" or label != "balanced":
                means = flight_means(g, METHODS)
            else:
                # Allow unpaired directions. Keep the four widths equally weighted
                # within every flight with at least one return for each width.
                sides = g.groupby(ID + ["fraction"])[METHODS].mean()
                by_width = sides.groupby(F + ["fraction"]).mean()
                means = by_width[by_width.groupby(F).original.transform("size") == 4].groupby(F).mean()
                g = g[g.set_index(F).index.isin(means.index)]
            assert len(means) and np.isfinite(means.to_numpy()).all()
            row = dict(**meta, sample=coverage, error_views=len(g),
                       error_originals=g.groupby(ID).ngroups, error_flights=len(means))
            for method in METHODS:
                row[method + "_cm"] = means[method].mean()
            for a in ("original", "clipped"):
                for b in ("shape", "selective"):
                    paired(row, means, a, b)
            result.append(row)
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "infer", "score", "summary"))
    parser.add_argument("--cache", type=Path, default=D / "internal/pose41")
    parser.add_argument("--adapter", type=Path, default=R / "ends/pnp/network.py")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    args = parser.parse_args()
    cache = args.cache
    if args.action == "prepare":
        prepare(cache)
    elif args.action == "infer":
        infer(cache, args.adapter, args.device)
    else:
        import pandas as pd
        path = cache / "views.csv.gz"
        if args.action == "score":
            d = measure(cache)
            d.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        d = pd.read_csv(path, float_precision="round_trip")
        table = summarize(d)
        print(table[["panel", "sample", "attempts", "returned", "error_originals",
                     "error_flights"] + [m+"_cm" for m in METHODS]].round(3).to_string(index=False))
        (D / "results").mkdir(exist_ok=True)
        table.to_csv(D / "results/pose_41.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
