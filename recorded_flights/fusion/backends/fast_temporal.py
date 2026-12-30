"""Generate independent frame-level DA2 maps for companion temporal recordings."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from fast import BASE, F, digest, hf_model


@torch.inference_mode()
def run(dirs, da2):
    torch.set_num_threads(2)
    torch.manual_seed(2025)
    params = argparse.Namespace(da2=da2, da2_size=252)
    identity = {}
    predict = hf_model("da2", params, identity)
    print("Loaded DA2", flush=True)
    for root in dirs:
        folder = Path(root)
        path = folder / "rgb.npy"
        expected = 615 if folder.name == "rank1" else 1755
        deadline = time.monotonic() + 900
        while (
            not (folder / "ready.txt").exists()
            or not path.exists()
            or path.stat().st_size < expected * 216 * 384 * 3
        ):
            if time.monotonic() > deadline:
                raise RuntimeError(f"File unavailable: {path}")
            time.sleep(3)
        images = np.load(path, mmap_mode="r")
        if images.dtype != np.uint8 or images.shape != (expected, 216, 384, 3):
            raise ValueError((images.shape, images.dtype))
        arr = np.empty((len(images), 108, 192), np.float32)
        h = hashlib.sha256()
        start = time.perf_counter()
        for i in range(0, len(images), 8):
            buf = images[i : i + 8].copy()
            if np.any(~buf.any((1, 2, 3))):
                raise ValueError(f"Empty RGB row within block {i}")
            h.update(buf)
            vals = predict(buf)
            arr[i : i + 8] = (
                F.interpolate(vals[:, None], (108, 192), mode="bilinear", align_corners=False)[
                    :, 0
                ]
                .cpu()
                .numpy()
            )
            if i % 128 == 0:
                print(
                    "temporal",
                    len(images),
                    i,
                    round(time.perf_counter() - start, 2),
                    flush=True,
                )
        if (arr <= 0).any() or not np.isfinite(arr).all():
            raise RuntimeError("Invalid DA2 prediction")
        tmp = folder / "da2.npy.partial"
        dst = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=arr.shape)
        dst[:] = arr
        dst.flush()
        del dst
        meta = dict(
            identity,
            name="da2",
            rows=len(arr),
            source="rgb.npy",
            input_shape=list(images.shape),
            output_shape=list(arr.shape),
            batch=8,
            invalid_pixels=0,
            resize="bilinear, align_corners=False",
            image_bytes_sha256=h.hexdigest(),
            maps_sha256=digest(tmp),
            runtime_s=time.perf_counter() - start,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            cuda=torch.version.cuda,
            numpy=np.__version__,
        )
        (folder / "da2.json").write_text(json.dumps(meta, indent=2) + "\n")
        tmp.replace(folder / "da2.npy")
        print("Published", folder, meta, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--da2", type=Path, default=BASE / "da2")
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    run(args.folders, args.da2)
