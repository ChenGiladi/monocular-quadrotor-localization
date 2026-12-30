"""Group-held-out pose controls on the matched session and natural boundaries.

Run with assertions enabled after the matched feature, score and boundary
steps. Both ridge heads are refitted on CPU from the same eligible flights.
Use session for the four widths, boundary for all projected crossings and
visual for the subset annotated as a visible interruption. Only the latter
subset needs independent ratings. A return requires positive finite depth.

All contrasts are method minus control in cm. A suffix of _clip indicates
that the estimated axial depth is clipped along its own ray. Error components
are distance to the forward ray and absolute residual projected along its
unit direction. A negative reference projection puts the nearest point at
the camera, so the orthogonal identity then uses the line distance. Intervals use
20,000 paired whole-flight bootstrap draws, seed 301226, with fixed fits.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
MATCHED = HERE.parent / "matched"
sys.path.insert(0, str(MATCHED))
from train import AIRS, F, GROUPS, ID, K, O, name, optimize, read, update
from geometry import centers
from summary import complete, contrast

HEADS = ("original", "intact", "adapted")
METRICS = ("position", "ray", "along")
FOLDS = {"01": (30, 431), "02": (25, 344), "03": (37, 507)}


def partitions():
    layers = pd.read_csv(MATCHED / "session/folds.csv", dtype={"session": str})
    fit = layers[layers.panel == "adapt"]
    test = layers[layers.panel == "test_new"]
    assert not fit.duplicated(F).any() and not test.duplicated(F).any()
    assert len(fit) == 46 and fit.originals.sum() == 641
    assert len(test) == 8 and test.originals.sum() == 160
    assert not set(map(tuple, fit[F].values)).intersection(map(tuple, test[F].values))
    assert (layers.seq.str[:2] == layers.session).all()
    for fold, expected in FOLDS.items():
        allowed = fit["fold_" + fold] == "fit"
        assert (allowed == (fit.session != fold)).all()
        assert (int(allowed.sum()), fit.loc[allowed, "originals"].sum()) == expected
        assert ((test["fold_" + fold] == "test") == (test.session == fold)).all()
    return fit, test


def fit_heads(source, eligible, fold):
    cells, features, previous, targets = source
    allowed = eligible.loc[eligible["fold_" + fold] == "fit"]
    cropped = cells[cells.seq.isin(allowed.seq)]
    intact = cropped[cropped.fraction == 1]
    assert (cropped.seq.str[:2] != fold).all()
    assert len(cropped) == 7 * len(intact) and not intact.duplicated(ID).any()
    counts = intact.groupby("seq").size()
    assert counts.to_dict() == allowed.set_index("seq").originals.to_dict()
    heads = {}
    for label, train in (("intact", intact), ("adapted", cropped)):
        # Subset the tensors too, before the four-flight-fold penalty search.
        rows = train.index.to_numpy()
        params, penalty, _, _ = optimize(train.reset_index(drop=True),
                                         features[rows], previous[rows], targets[rows])
        heads[label] = params
        print(train.air.iloc[0], "omit", fold, label, "flights", train.seq.nunique(),
              "usable", int((train.scale >= 0).sum()), "of", len(train),
              "penalty", penalty, flush=True)
    return heads, np.percentile(intact.ref_z, [5, 95])


def errors(q, truth, limits):
    valid = np.isfinite(q).all(axis=1) & (q[:, 2] > 0)
    p = np.where(valid[:, None], q, np.nan)
    direction = p / np.linalg.norm(p, axis=1)[:, None]
    projection = (direction * truth).sum(axis=1)
    foot = np.maximum(projection, 0)
    across = 100 * np.linalg.norm(truth - foot[:, None] * direction, axis=1)
    line = 100 * np.linalg.norm(truth - projection[:, None] * direction, axis=1)
    clipped = p * (np.clip(p[:, 2], *limits) / p[:, 2])[:, None]
    result = {"_backward": projection < 0}
    for suffix, estimate in (("", p), ("_clip", clipped)):
        residual = estimate - truth
        total = 100 * np.linalg.norm(residual, axis=1)
        along = 100 * np.abs((residual * direction).sum(axis=1))
        np.testing.assert_allclose(total**2, line**2 + along**2, atol=1e-8)
        result[suffix + "_position"] = total
        result[suffix + "_ray"] = across
        result[suffix + "_along"] = along
    return result


def score(air, fit, test):
    source = read(air, GROUPS)
    data, features, corners, _ = read(air, ["session", "natural"])
    assert set(data.seq) == set(test.seq)
    assert set(source[0].seq) == set(fit.seq) and set(fit.seq).isdisjoint(data.seq)
    assert data[data.group == "session"].groupby("seq").idx.nunique().to_dict() == (
        test.set_index("seq").originals.to_dict())
    output = []
    for fold, part in data.groupby(data.seq.str[:2]):
        heads, limits = fit_heads(source, fit, fold)
        block = part[["group", *K, "scale"]].copy()
        reference = part[["ref_x", "ref_y", "ref_z"]].to_numpy()
        assert np.isfinite(reference).all() and (reference[:, 2] > 0).all()
        for label in HEADS:
            if label == "original":
                uv = corners[part.index]
            else:
                params = heads[label]
                uv = update(part, features, corners, params)[part.index]
                unseen = np.array([r.scale >= 0 and name(r.scale, r.anchor) not in params
                                   for r in part.itertuples()])
                # The matched update leaves an untrained output cell unchanged.
                np.testing.assert_array_equal(uv[unseen], corners[part.index][unseen])
                block[label + "_unseen"] = unseen
            position = centers(air, uv)
            position[part.scale.to_numpy() < 0] = np.nan
            for key, values in errors(position, reference, limits).items():
                block[label + key] = values
        output.append(block)
    return pd.concat(output, ignore_index=True)


def verify_against_archive(data):
    session = pd.read_csv(O / "measurements.csv.gz", dtype={"fold": str})
    session = session[(session.group == "session") & (session.fit == "omit")]
    assert (session.fold == session.seq.str[:2]).all()
    boundary = pd.read_csv(O / "boundary.csv.gz")
    boundary = boundary[boundary.group == "natural"]
    assert len(session) == 1120 and len(boundary) == 236
    keys = ["group", *K]
    prior = pd.concat([session, boundary], ignore_index=True)
    joined = data.merge(prior, on=keys, validate="one_to_one", suffixes=("", "_ref"))
    assert len(joined) == len(data) == len(prior)
    assert (joined.scale == joined.scale_ref).all()
    for label, old in (("original", "raw"), ("adapted", "trained")):
        for field, suffix in (("_position", ""), ("_clip_position", "_cap"),
                              ("_ray", "_floor")):
            np.testing.assert_allclose(joined[label + field], joined[old + suffix],
                                       atol=1e-4, rtol=0, equal_nan=True)
    return joined[data.columns.tolist() + ["visual"]]


def aggregate(panel, part):
    width = part.fraction.iloc[0]
    views = 1 if width == 1 else 2
    assert (part.groupby(ID).size() == views).all() and not part.duplicated(K).any()
    assert set(part.keep) == ({"both"} if views == 1 else {"left", "right"})
    variants = list(HEADS) + [head + "_clip" for head in HEADS]
    columns = [m + "_" + k for m in variants for k in METRICS]
    valid = part[[head + "_position" for head in HEADS]].notna()
    n, flights = complete(part, columns)
    assert len(flights) >= 2
    common = part[valid.all(axis=1)]
    shared = common[common.groupby(ID).idx.transform("size") == views]
    assert len(shared) == n * views
    backward = {head + "_behind_ray": int(shared[head + "_backward"].sum())
                for head in HEADS}
    coverage = dict(panel=panel, width=width, attempted_views=len(part),
                    attempted_originals=len(part) // views, detected=int((part.scale >= 0).sum()),
                    original_returns=int(valid.original_position.sum()),
                    intact_returns=int(valid.intact_position.sum()),
                    adapted_returns=int(valid.adapted_position.sum()),
                    intact_unseen=int(part.intact_unseen.sum()),
                    adapted_unseen=int(part.adapted_unseen.sum()),
                    shared_returns=int(valid.all(axis=1).sum()), paired_views=n * views,
                    paired_originals=n, flights=len(flights), **backward)
    pairs = [(method + suffix, base + suffix) for suffix in ("", "_clip")
             for method, base in (("intact", "original"), ("adapted", "original"),
                                  ("adapted", "intact"))]
    pairs += [(head + "_clip", head) for head in HEADS]
    for metric in METRICS:
        for method, base in pairs:
            left, right = flights[method + "_" + metric], flights[base + "_" + metric]
            yield dict(**coverage, metric=metric, method=method, control=base,
                       mean_cm=left.mean(), control_cm=right.mean(), **contrast(left - right))


def main():
    fit, test = partitions()
    scored = pd.concat([score(a, fit[fit.air == a], test[test.air == a]) for a in AIRS],
                       ignore_index=True)
    scored = verify_against_archive(scored)
    session = scored[scored.group == "session"]
    panels = [("session", session[session.fraction == w]) for w in (1., .75, .5, .25)]
    boundary = scored[scored.group == "natural"]
    panels.append(("boundary", boundary))
    visible = boundary[boundary.visual == "yes"]
    if len(visible):
        panels.append(("visual", visible))
    else:
        print("Visual interruption analysis skipped because no affirmative ratings are available.")
    result = pd.DataFrame([row for panel, part in panels for row in aggregate(panel, part)])
    result.rename(columns={k: k + "_cm" for k in ("diff", "lo", "hi", "min_loo", "max_loo")},
                  inplace=True)
    assert not result.duplicated(["panel", "width", "metric", "method", "control"]).any()
    assert np.isfinite(result.select_dtypes("number")).all().all()
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    result.to_csv(out / "pose_refits.csv", index=False, float_format="%.10f")
    print(result[(result.metric == "position") & (result.method == "adapted") &
                 (result.control == "intact")].round(3).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
