# Visibility and recorded-flight checks

From the repository root, use Python 3.12 with [the pinned packages](../requirements.txt). On Linux or macOS run the following.

~~~sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B bench/verify_simulation.py
.venv/bin/python -B experiments/run.py
.venv/bin/python -B benchmark.py refit
~~~

The [student guide](../START_HERE_HE.md) covers Windows and the research questions. The [expected report](../benchmarks/visibility/report.md) shows the denominators, differences and intervals. The default runs the simulation diagnostics. For a separate real-flight check, use a local copy of the lab's field folder. The two input files are external to this repository.

~~~sh
.venv/bin/python -B experiments/run.py flight --field ../Quadrotor_Lab/field
~~~

Use `all --field ../Quadrotor_Lab/field` instead of `flight` with the same path to run both. Optionally install Matplotlib and run `python -B experiments/run.py figures` in the activated environment after simulation. Supply `--field` to add the flight figure. New results go to `outputs/research/`. Repeated runs replace those outputs.

## What the checks measure

1. **Bearing.** [bearings.py](bearings.py) computes the minimum possible error along two camera rays and estimates range from the angle between the sides of the detection. The fit uses only training scenes. [paired.py](paired.py) subtracts the visible-parts error from each ray bound on the same observations. The geometric control adapts equations 5 and 6 in [Moldagalieva and Hönig](https://doi.org/10.1109/MRS60187.2023.10416772) to a common detection. Here the side rays have unit axial component before summing and normalizing.
2. **Clipping.** [clip.py](clip.py) uses reference pose only to identify fully contained targets and choose which side to trim. It removes columns from the right for nonnegative target X, otherwise from the left. The uncut image and three crops retain 100, 75, 50 and 25 percent of the recovered horizontal span, rounding up. The principal point shifts with the left edge. The estimators receive only RGB and adjusted intrinsics. A blank error in the paired CSV signals a missed detection. Only frames detected at all four levels enter paired comparisons.
3. **Statistics.** Each observed scene has equal weight. The 95% intervals use 10,000 paired scene bootstrap draws stratified by motion family, seed 25904. The clip JSON rows are [mean, lower, upper] in cm. The field `gap` gives front minus parts, and `box_gap` gives censored envelope minus parts. In `paired.json`, the order is bright median then recovered box ray. These are exploratory pointwise comparisons.
4. **Recorded flight.** [gate.py](gate.py) checks the input hashes, decodes a local recording and checks the component counts against the archived run. The input files are `R02_D1.mp4` and `detector.csv` from the local lab kit or supplementary package. The clip is a crop of DPJAIT R02_D1, stationary camera 55260362. Frame indices start at zero. The top and left box edges are inclusive and the bottom and right edges are exclusive. There is no reference body center in these boxes. The local lab clip is a 960 by 540 H.264 re-encoding from (800, 500) at 25 fps, paired with the original detection CSV. The original unprocessed recording will not satisfy the input hash. See the [original dataset](https://zenodo.org/records/14748573) and [Rosner et al.](https://doi.org/10.1038/s41597-025-04521-y). OpenCV 4.13.0 was used for the reference counts. Changes in video decoding can affect color thresholds.

## MAV6D

The [MAV6D authors](https://github.com/WindyLab/MAV6D) provide RGB images, poses, 6D box labels and masks. Use the dataset link on their page. The images are not redistributed here. This optional local check requires no model training. Use one of the original model directories, with original filenames and the same nested paths under `JPEGImages`, `mask`, `labels` and `labels_yolo6d`. Keep `test.txt` for a frozen audit and `train.txt` for development. Extract the data outside the public repository or under `private/MAV6D/`.

~~~powershell
.\.venv\Scripts\python.exe -B experiments/mav6d_check.py private/MAV6D/phantom4 --limit 1
.\.venv\Scripts\python.exe -B experiments/mav6d_check.py private/MAV6D/mavic2 --limit 1
~~~

The reader strips the original computer's path up to `JPEGImages/`. It pairs files by relative name. Use `--split train` for development. Remove `--limit 1` to check a complete local split. Review `outputs/mav6d/<vehicle>/<split>/frames.csv` and `summary.json`, including any missing rows. Limited runs have a suffix such as `test_first_1`. Failing checks exit with a nonzero status.

| Field | Interpretation |
|---|---|
| `outside_corners` | How many of the eight projected box corners fall outside the image. This screens for potential clipping. Inspect RGB to confirm actual visibility. |
| `projection_max_px` | Maximum image discrepancy over nine labeled points. A value at or above 0.1 pixel requests review of the convention. This tolerance is for label consistency only. |
| `box_center_x_m`, `box_center_y_m`, `box_center_z_m` | Center of the annotation box in the camera frame, only when projection is consistent. Confirm the relationship to the desired body center before computing position errors. |
| `hull_mask_iou` | Intersection over union of the projected box hull with the supplied mask, thresholded at 128. A value near one suggests the mask may encode the reference box. |
| `bright_overlap`, `recovered_overlap` | Does the frozen component intersect the projected hull at any pixel? A weak diagnostic of association. |

The camera model and Phantom 4 limits follow the numerical calibration in the distributed `util.py`. The Mavic 2 annotation bounds match [this published implementation](https://github.com/anonymiros-bot/YOLOv5-6D-Pose/blob/main/pnp_eval_all_real_mavic2.py). The reader applies the second pose block (translation followed by an xyzw quaternion), the static Vicon-to-camera transform and lens distortion. No external Python file is imported. Check camera motion and timestamp conventions before expanding to other sessions. File stems alone do not establish synchronization.

**Scope of the initial check.** The released test lists contained 5,058 Phantom 4 and 4,962 Mavic 2 entries. Only the first image of each list was checked locally. Each example had two out-of-frame box corners. The maximum discrepancies were 0.00105 and 0.00088 pixels. Hull-mask overlap exceeded 0.99 in both examples. The bright detector selected a component outside both hulls. Two examples establish file compatibility only.

**Avoid leakage.** Never pass the supplied pose, projected hull, mask or reference crop coordinates to an estimator in an RGB-only comparison. A separate experiment using an annotated mask must be labeled accordingly. The annotation box center is displaced from the tracking origin by about 5.68 cm for Phantom 4 and 9.24 cm for Mavic 2. Neither aircraft is the nominal red model. Keep the original detector fixed for the transfer check. Treat any new detector, dimensions or orientation inputs as a separate method and evaluate it on independent flights.

## When is a physical pilot still useful?

Existing data could support an independent test if the target geometry, measured center, timing, calibration and imagery match the claim. For the original painted, nearly aligned target, use [the bench protocol](../bench/README.md) if any essential quantity remains unavailable. Include missed detections and false associations in the report.
