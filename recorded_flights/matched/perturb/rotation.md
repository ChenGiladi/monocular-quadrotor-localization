# Simulated changes in target orientation and size

After a 30° yaw change in either direction, the two-mask model with depth had lower mean position error than visible parts on all detections and on detections shared with the nominal run. For a 15% increase or decrease in target size, the corresponding intervals included zero. The single-mask depth model's mean error after rotation was lower on all detections and higher on shared detections. Both of its intervals included zero.

## Reproduce the comparison

Use Python 3.11 or later and NumPy. The [frozen simulation revision](https://github.com/ChenGiladi/monocular-quadrotor-localization/tree/d764fa6dc59a9403cd0a5c0b1e746912b59ed76e) contains the predictions, ground truth, frame timestamps and scene identifiers. The script checks the reference manifest and the SHA-256 digest of every input it reads. It recalculates Euclidean position errors from the stored coordinates. It requires neither a renderer nor model weights.

Run from the experiment root. Skip the first two commands if that checkout already exists.

~~~sh
git clone https://github.com/ChenGiladi/monocular-quadrotor-localization.git study
git -C study checkout d764fa6dc59a9403cd0a5c0b1e746912b59ed76e
python -B matched/perturb/rotation.py study --check
~~~

Omit `--check` to regenerate [the aggregate table](rotation.csv). The inputs are `reference.sha256`, the selected scene files under `data/test`, `data/yaw` and `data/scale`, and the corresponding `results/*_rows.json`, `results/*_all.json` and perturbation `results/*_summary.json` files.

## Read the table

* The 32 nominal scenes use the seeds in both perturbation panels. All three estimators use the same detection set within a condition. The source keys `support`, `depth` and `enhanced` denote visible parts, the depth-assisted tree and the two-mask tree with depth.
* `all` includes every detection in the named condition. `common` requires detections in the nominal and changed runs at the same time in the same scene. `available_timestamps` counts opportunities before detection, including only times present in both simulations for the paired subsets. Contact times may differ. A scene with no shared detection contributes no paired mean. This leaves 32 scenes for yaw and 31 for size.
* The script averages 3-D Euclidean errors in centimetres within each observed scene and weights these scene means equally. A negative comparator-minus-visible value favors the comparator. The rows ending in `_minus_nominal` measure the change from nominal on shared timestamps. Their contrast columns measure the change in the difference between estimators.
* The `_lo` and `_hi` columns give the 2.5th and 97.5th percentiles from 10,000 bootstrap resamples of whole scenes within each motion family, with seed 161226. All methods and matched conditions share each draw. Intervals are pointwise. The shared subset excludes newly detected fragments and describes performance conditional on detection in both runs.

