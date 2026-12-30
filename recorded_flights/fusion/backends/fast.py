"""Predict single-image depth on the frozen RGB arrays, independently of target masks and labels."""

import argparse
import gc
import hashlib
import json
import os
import platform
import time
from dataclasses import replace
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
import numpy as np
import torch
from fast_acquire import (
    APPLE_CODE,
    APPLE_SHA,
    BASE,
    MODELS,
    WEIGHT_S,
    check_apple_source,
    digest,
)
from torch.nn import functional as F

INTERNAL = BASE.parent
F_PX = 395.88
FY_PX = 395.82
GPU = "cuda"


def hf_model(key, args, meta):
    import transformers
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    repo, rev, sha = MODELS[key]
    folder = args.da2 if key == "da2" else args.models_dir / key
    if digest(folder / "model.safetensors") != sha:
        raise ValueError("Incorrect HF weight")
    proc = AutoImageProcessor.from_pretrained(folder, local_files_only=True, use_fast=False)
    fp = {"dtype": torch.float16} if key == "dpt" else {}
    net = (
        AutoModelForDepthEstimation.from_pretrained(folder, local_files_only=True, **fp)
        .eval()
        .to(GPU)
    )
    if key == "da2" and net.config.depth_estimation_type != "metric":
        raise ValueError("Metric model required")
    sizes = {"size": {"width": args.da2_size, "height": args.da2_size}} if key == "da2" else {}
    meta.update(
        model_id=repo,
        revision=rev,
        checkpoint_sha256=sha,
        transformers=transformers.__version__,
        precision="float32" if key == "da2" else "float16 weights and autocast",
        convention="metric depth (m)" if key == "da2" else "relative inverse depth",
        processor=type(proc).__name__,
        processor_parameters=sizes,
        config_sha256=digest(folder / "config.json"),
        processor_sha256=digest(folder / "preprocessor_config.json"),
    )

    def predict(images):
        x = proc(images=list(images), return_tensors="pt", **sizes).pixel_values.to(GPU)
        meta["network_hw"] = list(x.shape[2:])
        with torch.autocast("cuda", dtype=torch.float16, enabled=key != "da2"):
            return net(pixel_values=x).predicted_depth.float()

    return predict


def apple_network(args, meta):
    import sys

    source = args.apple_weights / "src"
    if (source / "depth_pro_2").is_dir():
        check_apple_source(source / "depth_pro_2")
        sys.path.insert(0, str(source))
    import depth_pro_2
    from depth_pro_2 import PRESETS, create_model_and_transforms

    check_apple_source(Path(depth_pro_2.__file__).parent)
    file = args.apple_weights / WEIGHT_S
    sha = APPLE_SHA
    if digest(file) != sha:
        raise ValueError("Incorrect Apple weight")
    cfg = replace(PRESETS["depthpro2-s"], checkpoint_uri=str(file), fov_checkpoint_uri=None)
    net, transform = create_model_and_transforms(cfg, device=GPU, precision=torch.bfloat16)
    meta.update(
        model_id="apple/DepthPro2/depthpro2-s",
        checkpoint=WEIGHT_S,
        checkpoint_sha256=sha,
        source_revision=APPLE_CODE,
        convention="metric camera axial depth (m)",
        network_hw=[224, 384],
        focal_px=args.focal,
        precision="SDK bfloat16 autocast, float32 head",
        frames=1,
    )
    return net, transform


def apple(args, meta):
    net, transform = apple_network(args, meta)
    if args.cuda_graph:
        return apple_graph(net, transform, args.focal, meta)

    # The first axis is temporal. Each SDK call therefore processes a single, unrelated image.
    def predict(images):
        return torch.stack(
            [net.infer(transform(im), f_px=args.focal)["depth"] for im in images]
        )

    return predict


def apple_graph(net, transform, focal, meta, window=1):
    """Capture one independent Apple SDK call. The graph has no temporal state."""
    static = torch.zeros((window, 3, 216, 384), device=GPU, dtype=torch.float32)
    f = torch.as_tensor(focal, device=GPU, dtype=torch.float32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            net.infer(static, f_px=f)
    torch.cuda.current_stream().wait_stream(stream)
    # timm normally builds the same positions via a CPU-to-GPU copy at every call.
    # Cache these constants for this shape only while recording the call.
    graph = torch.cuda.CUDAGraph()
    original = net.encoder.rope.get_embed
    cached = {}

    def fixed_embed(shape):
        k = tuple(shape)
        if k not in cached:
            cached[k] = original(shape=shape)
        return cached[k]

    net.encoder.rope.get_embed = fixed_embed
    try:
        net.infer(static, f_px=f)
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            output = net.infer(static, f_px=f)["depth"][-1]
    finally:
        net.encoder.rope.get_embed = original
    meta["cuda_graph"] = True
    meta["exact_sdk_rechecks"] = 0

    def predict(images):
        result = []
        if not cached or f.ndim != 0:
            raise ValueError("Missing fixed positions")
        for im in images:
            clip = [im] if im.ndim == 3 else im
            if len(clip) != window:
                raise ValueError("Invalid window")
            static.copy_(torch.stack([transform(frame) for frame in clip]))
            graph.replay()
            result.append(output.clone())
            if meta["exact_sdk_rechecks"] < 3:
                check = net.infer(
                    torch.stack([transform(frame) for frame in clip]), f_px=focal
                )["depth"][-1]
                if not torch.equal(check, result[-1]):
                    raise ValueError(
                        f"CUDA graph changes SDK answer; max abs {torch.max(torch.abs(check - result[-1])).item()} median ratio {torch.median(check / result[-1]).item()}"
                    )
                meta["exact_sdk_rechecks"] += 1
        return torch.stack(result)

    return predict


@torch.inference_mode()
def run(key, args, images):
    path = args.output / f"{key}.npy"
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".npy.partial")
    n = len(images)
    block = args.batch or {"da2": 8, "dp2": 16, "dpt": 2, "da3s": 4, "da3m": 1}[key]
    meta = {
        "name": key,
        "rows": n,
        "source": args.input.name,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "input_shape": list(images.shape),
        "output_shape": [n, 108, 192],
        "batch": block,
        "resize": "bilinear, align_corners=False",
        "invalid": "NaN",
    }
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    if key.startswith("da3"):
        from fast_da3 import build

        predict = build(key, args, meta)
    else:
        predict = apple(args, meta) if key == "dp2" else hf_model(key, args, meta)
    torch.cuda.synchronize()
    print("Loaded", key, round(time.perf_counter() - t, 2), flush=True)
    data = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, 108, 192))
    h = hashlib.sha256()
    n_bad = 0
    start = time.perf_counter()
    for i in range(0, n, block):
        ims = images[i : i + block].copy()
        h.update(ims)
        val = predict(ims)
        dep = F.interpolate(
            val[:, None].float(), (108, 192), mode="bilinear", align_corners=False
        )
        arr = dep[:, 0].cpu().numpy()
        bad = ~np.isfinite(arr) | (arr <= 0)
        n_bad += int(bad.sum())
        arr[bad] = np.nan
        if np.any(bad.all(axis=(1, 2))):
            raise ValueError(f"No valid depth in a frame in block {i}")
        data[i : i + block] = arr
        count = i + len(arr)
        if i == 0 or count == n or i // 128 != count // 128:
            print(
                key,
                count,
                n,
                round(time.perf_counter() - start, 2),
                "s",
                round(torch.cuda.max_memory_allocated() / 2**20),
                "MiB",
                flush=True,
            )
    data.flush()
    del data
    meta.update(
        runtime_s=time.perf_counter() - start,
        total_s=time.perf_counter() - t,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        invalid_pixels=n_bad,
        image_bytes_sha256=h.hexdigest(),
        maps_sha256=digest(tmp),
    )
    info = path.with_suffix(".json.partial")
    info.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    info.replace(path.with_suffix(".json"))
    print("Published", key, json.dumps(meta), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+", choices=["da2", "dp2", "dpt", "da3s", "da3m"])
    p.add_argument("--input", type=Path, default=INTERNAL / "input/core.npy")
    p.add_argument("--apple-weights", type=Path, default=BASE / "dp2")
    p.add_argument("--da2", type=Path, default=BASE / "da2")
    p.add_argument("--focal", type=float, default=F_PX)
    p.add_argument("--focal-y", type=float, default=FY_PX)
    p.add_argument("--da2-size", type=int, default=252)
    p.add_argument("--batch", type=int)
    p.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Replay the exact Apple SDK for one image at a time",
    )
    p.add_argument("--models-dir", type=Path, default=BASE)
    p.add_argument("--output", type=Path, default=INTERNAL / "maps")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(2025)
    frames = np.load(args.input, mmap_mode="r")
    if frames.dtype != np.uint8 or frames.shape[1:] != (216, 384, 3):
        raise ValueError(frames.shape)
    for name in args.models:
        run(name, args, frames)
        gc.collect()
        torch.cuda.empty_cache()
