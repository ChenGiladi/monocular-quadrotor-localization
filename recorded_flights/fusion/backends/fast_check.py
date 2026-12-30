"""Verify native depth map alignment, weights, dimensions, and causal clip reuse."""

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter

import numpy as np
from fast_acquire import APPLE_SHA, BASE, MODELS, digest

FUSION = BASE.parents[1]
INPUT_HASHES = {
    "core": "d88843b959503d3951d5557889ac75a16eaaee52d8c18fd634fa557d5db86334",
    "static": "62ca4920ca126304db7c47711bb2e7c71c9f4ca382e066929f6db515af9f2479",
    "rank1": "595b8b790245c1ca0b4c7903929169543b71bc833d9de6b118cf6530b0dc9d54",
    "temporal": "49cd495162c2a3dd4ac5a59b177770eeafc6260f042303dd9c02240c0b4d9d45",
}


def require(passed, what):
    if not passed:
        raise ValueError(what)


def inputs(path, count, tag):
    images = np.load(path, mmap_mode="r")
    require(images.dtype == np.uint8 and images.shape == (count, 216, 384, 3), path)
    require(
        hashlib.sha256(images).hexdigest() == INPUT_HASHES[tag],
        f"{tag} RGB byte order or content",
    )
    return images


def maps(folder, key, count, tag):
    path = folder / f"{key}.npy"
    meta = json.loads(path.with_suffix(".json").read_text())
    weights = APPLE_SHA if key.startswith("dp2") else MODELS[key][2]
    require(meta["checkpoint_sha256"] == weights, f"{key} weight")
    require(meta["rows"] == count and meta["name"] == key, f"{key} row count")
    require(meta["image_bytes_sha256"] == INPUT_HASHES[tag], f"{key} input")
    require(digest(path) == meta["maps_sha256"], f"{key} file hash")
    a = np.load(path, mmap_mode="r")
    require(
        a.shape == (count, 108, 192) and a.dtype == np.float32 and a.flags.c_contiguous, path
    )
    invalid = 0
    for start in range(0, len(a), 128):
        chunk = a[start : start + 128]
        valid = np.isfinite(chunk) & (chunk > 0)
        require(
            valid.any((1, 2)).all() and (valid | np.isnan(chunk)).all(), f"{key} invalid values"
        )
        invalid += int((~valid).sum())
    require(meta["invalid_pixels"] == invalid, f"{key} invalid pixel count")
    print(tag, key, len(a), meta["maps_sha256"], "invalid pixels", invalid, flush=True)
    return a, meta


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def static():
    root = FUSION / "internal"
    core = inputs(root / "input/core.npy", 650, "core")
    full = inputs(root / "input/rgb.npy", 8011, "static")
    require(np.array_equal(full[:650], core), "static prefix")
    for key in ["da2", "dp2"]:
        maps(root / "maps", key, 8011, "static")
    for key in ["da3s", "da3m", "dpt"]:
        _, meta = maps(root / "maps", key, 650, "core")
        if key == "da3m":
            require(
                np.isclose(meta["processed_fx"], 395.88 * 504 / 384)
                and np.isclose(meta["processed_fy"], 395.82 * 280 / 216),
                "DA3 transformed focal lengths",
            )


def temporal(rank1):
    tag = "rank1" if rank1 else "temporal"
    episodes = 41 if rank1 else 117
    root = FUSION / "track/internal"
    if rank1:
        root = root / "rank1"
    images = inputs(root / "rgb.npy", episodes * 15, tag)
    if not rank1:
        require(
            hashlib.sha256(images[:615]).hexdigest() == INPUT_HASHES["rank1"], "temporal prefix"
        )
    views = read_csv(root / "views.csv")
    streams = read_csv(root / "streams.csv")
    require(len(views) == len(images) and len(streams) == episodes * 27, "panel size")
    maps(root, "da2", len(views), tag)
    single, smeta = maps(root, "dp2", len(views), tag)
    causal, meta = maps(root, "dp2w4", len(streams), tag)
    for record, index in ((smeta, "views.csv"), (meta, "streams.csv")):
        require(
            record["index"] == index and record["index_sha256"] == digest(root / index), index
        )
    stream_idx = {(r["episode"], r["arm"], int(r["frame"])): int(r["view"]) for r in streams}
    require(len(stream_idx) == len(streams), "duplicate stream row IDs")
    unique = {}
    sizes = Counter()
    for j, row in enumerate(streams):
        eid, arm, t = row["episode"], row["arm"], int(row["frame"])
        times = range(max(0, t - 3), t + 1)
        clip = tuple(stream_idx[eid, arm, k] for k in times)
        for k, v in zip(times, clip, strict=True):
            r = views[v]
            require(
                (int(r["view"]), r["episode"], int(r["frame"])) == (v, eid, k), "bad stream row"
            )
            require(r["condition"] == (arm if 4 <= k <= 6 else "clean"), "wrong history arm")
        for left, right in itertools.pairwise(clip):
            require(
                int(views[left]["idx"]) + 1 == int(views[right]["idx"])
                and int(views[left]["stamp"]) < int(views[right]["stamp"]),
                "nonconsecutive images",
            )
        sizes[len(clip)] += 1
        if len(clip) == 1:
            require(
                np.array_equal(causal[j], single[clip[0]], equal_nan=True),
                "initialization mismatch",
            )
        if clip in unique:
            require(
                np.array_equal(causal[j], causal[unique[clip]], equal_nan=True),
                "same history mismatch",
            )
        unique[clip] = j
    require(len(unique) == episodes * 19 == meta["unique_view_tuples"], "unique clip count")
    require(
        {str(k): v for k, v in sizes.items()} == meta["window_length_counts"], "window lengths"
    )
    print(tag, "unique histories", len(unique), "window counts", dict(sizes), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["static", "temporal", "all"])
    scope = parser.parse_args().scope
    if scope in ("temporal", "all"):
        temporal(True)
        temporal(False)
    if scope in ("static", "all"):
        static()
