# Optional experiments

Always start from a separate copy when running lower-level scripts. These commands can write to data, features or results. The standard commands in [README.md](README.md) preserve those directories. Every per-split index records the hash of each original NPZ and the generator identity. `reference.sha256` covers the supplied data, features and results. It describes the distributed experiment only.

## Regenerate camera frames

In a separate folder, copy the Python sources and package directories, leaving `data`, `features` and `results` out. Use a dedicated environment with NumPy, OpenCV, MuJoCo and PyOpenGL. The original renderer used Python 3.13 on Windows, NumPy 2.2.6, MuJoCo 3.16.0, PyOpenGL and the local OpenGL driver. Record driver and OS versions with new results. First try the smoke split.

```sh
python -B collect.py smoke
python -B collect.py train dev test yaw scale
python -B calibration.py collect
python -B replication.py collect
```

The generator skips existing NPZ files. Frames are captured before the dynamics step. The contact flag describes the ensuing step. A trajectory terminates on contact. A different rendering backend may change edge pixels. Compute new features for any changed RGB input and keep the experiment separate.

## Recompute depth and time the pipeline

The checkpoint is [Depth Anything V2 Metric Outdoor Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf/tree/fd2c22027eaf20374204f14099b8341e1925ad39). Use revision `fd2c22027eaf20374204f14099b8341e1925ad39` and its configuration, image processor and safetensors file in `models/metric-depth/`, or set `UAV_CKPT` to their local directory. SHA-256 of `model.safetensors` is `ad065c77a7421ca55159a1f0db9433397a607690f2d76bb8a6fc54b1be7a3124`. Weights are separate. The stored feature identities record the original checkpoint, precision and device.

The reference software used Python 3.12.3 under Linux on WSL2, PyTorch 2.10.0+cu128, Transformers 5.4.0, NumPy 2.2.5, scikit-learn 1.7.2 and OpenCV 4.13.0. Use a separate CUDA environment with compatible PyTorch, torchvision, Pillow and Transformers alongside the CPU requirements. For an independent run, use a working copy with the RGB files and archive any existing output first.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B batched.py train dev test yaw scale replica
python -B evaluation.py dev test yaw scale replica
python -B calibration.py score
python -B replication.py report
python -B evaluation.py timing
python -B repeat_time.py
```

Batched inference processes up to 16 images. Timing measures isolated single-image calls, including model inference for the depth baseline. The training feature file includes a check against single calls. Inspect the recorded calibration results in `results/radii.json` and the secondary event analysis in `results/replication.json`.

## Additional summaries and figures

The following commands operate on `results/` in the current working copy. The last command requires Matplotlib and produces PDF figures under `outputs/figures/`. The visibility analysis writes `diagnostics/visibility/diagnostics.json`.

```sh
python -B summary.py
python -B diagnostics/visibility/diagnose.py
python -B figures.py
```
