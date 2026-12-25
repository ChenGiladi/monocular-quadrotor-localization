# Locating a crossing quadrotor with one camera

[**התחלה מהירה בעברית · משימות, תוצאות צפויות והצעד הבא**](START_HERE_HE.md)

[Visibility results](benchmarks/visibility/report.md) · [Run the new experiments](experiments/README.md) · [Recorded flight check](experiments/README.md) · [MAV6D data check](experiments/README.md#mav6d) · [Bench pilot](bench/README.md)

How far away is the center of a drone when just one of its arms reaches the image edge? A full silhouette can give the wrong scale. This benchmark estimates the center from visible parts of a known red target and compares 15 methods on identical detections.

**All 500 simulated episodes, camera calibration, reference positions, cached depth statistics and predictions are included.** The quick check runs offline with Python 3.12 alone. The CPU experiment starts with the supplied RGB frames and two saved depth statistics per detection. Neither route requires a simulator, a model download or a GPU.

**New experiments.** After installing the pinned requirements below, run `python -B experiments/run.py` in the activated environment. It replays the fixed-ray diagnostic and controlled crops. The optional 1,514-frame DPJAIT check uses local data from the lab kit. The recorded video checks association only. The original 500 simulated episodes and 15-method comparison remain unchanged.

## First run

Extract the entire archive or clone this repository. Open a terminal in the folder containing `benchmark.py`. Use `py -3.12` on Windows or `python3.12` on Linux and macOS.

```sh
python3.12 -B benchmark.py
python3.12 -B tests/test_benchmark.py
```

A successful run prints `PASS | 75 scores`. It verifies the data and reference checksums, reconstructs 3D errors from predicted and true coordinates, and writes [the 15-method comparison](benchmarks/scores.csv) and recorded timing statistics to `outputs/score/`. The bundled CSV files allow inspection without installing Python. See [recorded latency](benchmarks/recorded_latency.csv).

## Refit on CPU

On Windows, from PowerShell, use the following commands. Activation is optional.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B geometry/check_geometry.py
.\.venv\Scripts\python.exe -B example.py
.\.venv\Scripts\python.exe -B benchmark.py refit
```

On Linux or macOS, run the equivalent commands below.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B geometry/check_geometry.py
.venv/bin/python -B example.py
.venv/bin/python -B benchmark.py refit
```

`example.py` saves a frame and its mask in `outputs/example/`. Its reference 3D error is 2.16 cm. The refit re-extracts masks, fits four ExtraTrees regressors and a width coefficient using only the training partition, runs the controls and the visible-parts estimator, scores calibration radii, and recomputes confidence intervals and event counts. It checks all 75 means against the frozen estimates within 0.0000001 m. The two timing sessions are always re-aggregated from measured samples. Output goes to `outputs/refit/`. Rerunning either mode replaces that mode's output files. The original inputs and results stay unchanged.

## Expected measurements

The score is mean 3D center error in centimeters. Average within each observed scene first, then give those scenes equal weight. Lower is better. The table shows four of the 15 methods.

| Data | Detections / images | Visible parts | Two masks + trees | Two masks + depth + trees | Depth + trees |
|---|---:|---:|---:|---:|---:|
| Nominal | 2,988 / 3,677 | 4.69 | 11.51 | 13.52 | 26.70 |
| Yaw ±30° | 738 / 919 | 44.66 | 27.36 | 24.95 | 34.47 |
| Scale ±15% | 707 / 916 | 31.16 | 28.20 | 26.23 | 32.71 |

The nominal experiment has detections in 125 of 128 scenes. The error ratios for the two-mask and depth baselines relative to visible parts are 2.45 and 5.69. Changing orientation or size violates the geometric assumptions. Report detection availability alongside all conditional errors.

The follow-up counts errors **strictly above 0.44 m** among 3,897 common detections in 158 of 160 new scenes. Visible parts had 14, recovered height had 54 and depth plus trees had 498. The threshold was chosen after exploration of the nominal test and checked on separate seeds. The rate ratio against depth is 35.57. This event measures position error. It does not measure collision probability.

The median per-image times were 2.17 vs 125.83 ms in session A and 2.02 vs 103.75 ms in B for visible parts and depth plus trees on a shared workstation with an RTX 3080. The timing experiment samples 125 images and takes a median over three trials per image, then across images. The width-only control is faster than visible parts. Timing depends on implementation and hardware.

## Data and splits

Each `data/<split>/<scene>.npz` contains RGB, camera intrinsics `K`, optical-to-world pose matrices `pose`, center coordinates `truth` in camera axes, `world` coordinates, `cmd`, `contact`, time `t`, seed, yaw angle in radians, scale and motion family. RGB has shape T × 120 × 160 × 3, uint8 at 5 Hz. Axes are right, down, forward in meters. The body measures 44 × 44 × 14 cm with a 61 cm span. The estimator assumes a nearly level calibrated camera, aligned target and distinguishable bright red front and shaded sides. The observed drone follows a prescribed trajectory. All 15 methods share a bright-component detector.

| Partition | Episodes | Purpose |
|---|---:|---|
| smoke | 4 | Simulator sanity checks |
| train | 64 | Fit model parameters |
| dev | 32 | Tune a new idea |
| cal | 48 | Calibrate scene-wise error radii |
| test | 128 | Fixed nominal evaluation |
| yaw, scale | 32 each | Paired shifts, reusing 32 nominal seed IDs |
| replica | 160 | Follow-up with new seeds |

A key such as `lateral_00.14` identifies zero-based frame 14 of `lateral_00.npz` within one split. Always retain the split when joining. In `features/<split>.json`, values are median log depth and its median absolute deviation within the bright mask. In `results/<split>_rows.json`, each detected frame has its true coordinates, estimates, errors and clipping flag. Files ending in `_all.json` retain frame counts for all scenes including empty detections. Results use paired bootstrap samples of scenes within motion family. The mean error uses 10,000 draws over observed scenes. The threshold follow-up uses 20,000 draws including empty scenes and pools detections within each draw.

## Try another method

Edit only `estimate(rgb, K)` in [candidate.py](candidate.py) and run `python -B compare.py dev` using the virtual environment. This produces per-frame coordinates, matched errors and clipping flags under `outputs/candidate/`. The default implementation reproduces the visible-parts estimate at 4.7991 cm on development data. The harness requires one finite 3-vector per shared detection, so hard cases cannot disappear. Develop on train and dev. Lock the method before using test, yaw, scale or replica. An altered detector needs a new evaluation of both detection rates and conditional accuracy.

## Code map

* [geometry/observer.py](geometry/observer.py) implements the visible-parts, bright and shadow extent, face width and box projection controls. `support_only(rgb,K)` returns a center or `None` on a miss.
* [evaluation.py](evaluation.py) implements mask features, fitted baselines, matching, timing and scene-based comparisons. The name `depth` refers to depth features combined with mask geometry and a fitted regressor.
* [calibration.py](calibration.py) fits fixed and scaled radii on separate calibration sequences. [replication.py](replication.py) tests four error cutoffs.
* [Advanced reproduction](REPRODUCE.md) covers optional simulator, GPU and plotting runs. The basic benchmark needs none of these extra components.
