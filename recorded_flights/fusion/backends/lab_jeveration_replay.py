"""Reproduce the two independent Jeveration inference processes in RGB row order."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

BACKEND = Path(__file__).with_name("lab_jeveration.py")
UPSTREAM = "e0cc08bb8fa4a0c0c060cd189e55901010c2c92c"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run_part(args, frames, first, stop):
    folder = args.output / f"rows_{first}_{stop}"
    folder.mkdir()
    input_path = folder / "rgb.npy"
    np.save(input_path, frames[first:stop], allow_pickle=False)
    subprocess.run([
        sys.executable, "-B", str(BACKEND), "--source", str(args.source),
        "--assets", str(args.assets), "--input", str(input_path), "--output", str(folder),
        "--limit", str(stop-first), "--batch", "4", "--layer-mib", "1200", "--gpu-mib", "3900"
    ], check=True)
    depth_path = folder / "jeveration.npy"
    info = json.loads((folder / "jeveration.json").read_text())
    if (info["batch"] != 4 or info["source_revision"] != UPSTREAM
            or info["script_sha256"] != digest(BACKEND) or info["rows"] != stop-first
            or info["maps_sha256"] != digest(depth_path)
            or info["image_bytes_sha256"] != hashlib.sha256(frames[first:stop]).hexdigest()):
        raise ValueError(f"Input order, output identity or execution settings changed in {folder}")
    depth = np.load(depth_path, mmap_mode="r", allow_pickle=False)
    if (depth.dtype != np.float32 or depth.shape != (stop-first,108,192)
            or np.isinf(depth).any() or np.isnan(depth).all(axis=(1,2)).any()
            or not np.nanmin(depth) > 0):
        raise ValueError(f"Invalid depth output in {folder}")
    return depth, info


def assemble(parts, source, frames, output):
    (z0, m0), (z1, m1) = parts
    for key in ("model_id", "revision", "backbone_revision", "checkpoint_sha256",
                "script_sha256", "precision", "batch", "versions", "network_hw"):
        if m0[key] != m1[key]:
            raise ValueError(f"Mismatch between runs in {key}")
    path = output / "jeveration.npy"
    full = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(len(frames),108,192))
    full[:len(z0)] = z0
    full[len(z0):] = z1
    full.flush()
    del full
    merged = np.load(path, mmap_mode="r", allow_pickle=False)
    for block, original in ((merged[:len(z0)], z0), (merged[len(z0):], z1)):
        if hashlib.sha256(block).digest() != hashlib.sha256(original).digest():
            raise ValueError("Merged depth maps differ from the component arrays")
    info = dict(m0, rows=len(frames), source=source.name, source_sha256=digest(source),
                maps_sha256=digest(path), image_bytes_sha256=hashlib.sha256(frames).hexdigest(),
                input_shape=list(frames.shape), output_shape=list(merged.shape),
                part_rows=[len(z0), len(z1)], parts=[m0["maps_sha256"], m1["maps_sha256"]],
                min_depth_m=float(np.nanmin(merged)), max_depth_m=float(np.nanmax(merged)))
    for key in ("runtime_s", "load_s", "total_s", "invalid_pixels"):
        info[key] = m0[key] + m1[key]
    for key in ("repeat_max_abs_m", "peak_allocated_mib"):
        info[key] = max(m0[key], m1[key])
    (output / "jeveration.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    print(path, merged.shape, info["maps_sha256"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "assets", "input", "output"):
        ap.add_argument("--"+key, type=Path, required=True)
    args = ap.parse_args()
    commit = subprocess.check_output(["git","-C",str(args.source),"rev-parse","HEAD"], text=True).strip()
    if commit != UPSTREAM:
        raise ValueError(f"Expected upstream revision {UPSTREAM}")
    if subprocess.check_output(["git","-C",str(args.source),"status","--porcelain","--","jeveration"]):
        raise ValueError("Changed files in upstream package")
    frames = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if frames.dtype != np.uint8 or frames.shape != (8011,216,384,3) or not frames.flags.c_contiguous:
        raise ValueError("Expected C-order RGB uint8 input [8011,216,384,3]")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise FileExistsError("Use an empty output directory")
    parts = [run_part(args, frames, start, stop) for start, stop in ((0,650),(650,8011))]
    assemble(parts, args.input, frames, args.output)


if __name__ == "__main__":
    main()

