"""Apple single images and strictly causal moving four-frame windows.

dp2.npy follows views.csv. dp2w4.npy follows streams.csv including all three
arms, because the same current view can follow different preceding views.
"""

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fast import BASE, F_PX, apple_graph, apple_network, digest


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def schedule(folder):
    views = read_csv(folder / "views.csv")
    streams = read_csv(folder / "streams.csv")
    windows = []
    history = defaultdict(list)
    for r in streams:
        eid, arm, frame, i = r["episode"], r["arm"], int(r["frame"]), int(r["view"])
        v = views[i]
        if (int(v["view"]), v["episode"], int(v["frame"])) != (i, eid, frame):
            raise ValueError("Stream/view mismatch")
        if v["condition"] != ("clean" if frame < 4 or frame > 6 else arm):
            raise ValueError("Unexpected intervention")
        prev = history[eid, arm]
        if len(prev) != frame:
            raise ValueError("Noncontiguous stream")
        if prev:
            last = views[prev[-1]]
            if int(last["idx"]) + 1 != int(v["idx"]) or int(last["stamp"]) >= int(v["stamp"]):
                raise ValueError("Frames out of order")
        prev.append(i)
        windows.append(tuple(prev[-4:]))
    if any(len(v) != 9 for v in history.values()):
        raise ValueError("Unexpected stream lengths")
    if {i for window in windows for i in window} != set(range(len(views))):
        raise ValueError("Missing views")
    return windows, views


def checked_prefix(folder, key, images, windows):
    if folder.name == "rank1":
        return None
    prev = folder / "rank1"
    if not (prev / f"{key}.json").is_file():
        return None
    meta = json.loads((prev / f"{key}.json").read_text())
    old = np.load(prev / f"{key}.npy", mmap_mode="r")
    if digest(prev / f"{key}.npy") != meta["maps_sha256"]:
        raise ValueError("Old prediction mismatch")
    n = meta["rgb_rows"]
    if hashlib.sha256(images[:n]).hexdigest() != meta["image_bytes_sha256"]:
        return None
    if key == "dp2w4" and schedule(prev)[0] != windows[: len(old)]:
        return None
    return old


@torch.inference_mode()
def run(args):
    BASE.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2025)
    torch.set_num_threads(2)
    common = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "source": "rgb.npy",
        "resize": "bilinear, align_corners=False",
        "invalid": "NaN",
    }
    net, transform = apple_network(args, common)
    checks = [{} for _ in range(5)]
    runners = {n: apple_graph(net, transform, args.focal, checks[n], n) for n in range(1, 5)}
    print("Captured causal calls", flush=True)
    for folder in args.folders:
        deadline = time.monotonic() + 900
        while not (folder / "ready.txt").is_file():
            if time.monotonic() > deadline:
                raise TimeoutError(folder)
            time.sleep(2)
        windows, views = schedule(folder)
        images = np.load(folder / "rgb.npy", mmap_mode="r")
        if images.shape != (len(views), 216, 384, 3) or images.dtype != np.uint8:
            raise ValueError(images.shape)
        h = hashlib.sha256(images).hexdigest()
        print(folder, len(images), len(windows), len(set(windows)), flush=True)
        tag = "rank1" if folder.name == "rank1" else "all"
        with (BASE / f"windows_{tag}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stream", "past3", "past2", "past1", "current"])
            for j, clip in enumerate(windows):
                w.writerow([j] + [""] * (4 - len(clip)) + list(clip))
        for key in ("dp2", "dp2w4"):
            t = time.perf_counter()
            order = [(i,) for i in range(len(views))] if key == "dp2" else windows
            index = "views.csv" if key == "dp2" else "streams.csv"
            target = folder / f"{key}.npy"
            temp = target.with_suffix(".npy.partial")
            old = checked_prefix(folder, key, images, windows)
            result = np.lib.format.open_memmap(
                temp, mode="w+", dtype=np.float32, shape=(len(order), 108, 192)
            )
            reused = len(old) if old is not None else 0
            if reused:
                result[:reused] = old
            current = np.load(folder / "dp2.npy", mmap_mode="r") if key == "dp2w4" else None
            seen = {}
            for j, clip in enumerate(order):
                if j < reused:
                    continue
                if clip in seen:
                    result[j] = result[seen[clip]]
                    continue
                seen[clip] = j
                if current is not None and len(clip) == 1:
                    result[j] = current[clip[-1]]
                else:
                    x = images[list(clip)]
                    val = runners[len(clip)]([x])
                    a = (
                        F.interpolate(
                            val[:, None], (108, 192), mode="bilinear", align_corners=False
                        )[0, 0]
                        .cpu()
                        .numpy()
                    )
                    a[(~np.isfinite(a)) | (a <= 0)] = np.nan
                    if not np.isfinite(a).any():
                        raise ValueError(f"Invalid output row {j}")
                    result[j] = a
                if j % 128 == 0:
                    print(
                        tag, key, j, len(order), round(time.perf_counter() - t, 1), flush=True
                    )
            bad = sum(
                int(np.isnan(result[k : k + 128]).sum()) for k in range(0, len(order), 128)
            )
            result.flush()
            del result
            meta = dict(
                common,
                name=key,
                rows=len(order),
                rgb_rows=len(views),
                index=index,
                index_sha256=digest(folder / index),
                image_bytes_sha256=h,
                output_shape=[len(order), 108, 192],
                invalid_pixels=bad,
                maps_sha256=digest(temp),
                unique_view_tuples=len(set(order)),
                prefix_rows_reused=reused,
                window_length_counts=dict(Counter(len(w) for w in order)),
                runtime_s=time.perf_counter() - t,
                sdk_bitwise_rechecks_by_length={
                    i: checks[i]["exact_sdk_rechecks"] for i in range(1, 5)
                },
            )
            meta["frames"] = (
                1 if key == "dp2" else "current and up to three preceding, same episode and arm"
            )
            target.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
            temp.replace(target)
            print(
                "Published",
                tag,
                key,
                len(order),
                meta["window_length_counts"],
                meta["runtime_s"],
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apple-weights", type=Path, default=BASE / "dp2")
    p.add_argument("--focal", type=float, default=F_PX)
    p.add_argument("folders", nargs="+", type=Path)
    run(p.parse_args())
