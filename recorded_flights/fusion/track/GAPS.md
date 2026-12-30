# Detection gaps in a two-drone recording

When the detector returns only one of two boxes, how far do the two tracks drift before a pair returns? Can the tracker still tell the aircraft apart? The audit uses every camera and every timestamp in R04_D2 of [DPJAIT v6](https://doi.org/10.5281/zenodo.14748573). The four synchronized views show one recording. A gap records missing detections. Neither physical occlusion nor disappearance of a particular aircraft is established by the box count.

## Sampling and prediction

* Scan all 14,128 timestamps per camera at 25 Hz. A run is a maximal consecutive sequence with fewer than two supplied detections, before any confidence filtering. Count the first subsequent frame with at least two detections as the return. No duration, motion or proximity threshold selects the runs. The duration summaries split at the history length.
* Require exactly two detections in each of the eight immediately preceding frames. Each confidence must be at least 0.5 and all rectangles must lie strictly inside the 1,924 by 1,082 image. Start in descending confidence order, breaking ties in file order. Link each subsequent pair by minimizing the sum of the two Euclidean center displacements from the preceding pair. Treat absolute cost or nearest-distance differences of at most 1e-9 pixel as ties. Reject tied assignments in the history. The exclusion columns give successive reasons.
* Hold the final two centers or extrapolate each from its final center using a separate least-squares slope in each image coordinate over the eight centers. Suspend both updates while the pair is unavailable. This avoids guessing which aircraft generated the remaining box. At the first return, predict both centers before the update. Then match the two highest-confidence boxes one-to-one by minimum total Euclidean distance to the predictions. A tie leaves the pair unresolved. This tests a single reacquisition step. There is no appearance model or feedback from the scoring references.

## Reference and score

Read each aircraft's five labeled markers at 100 Hz, sample 4i for zero-based video frame i. Require finite positions, valid residual flags and positive depth for all scored marker centroids. Average in 3-D before applying the calibrated camera transformation and lens distortion. The markers lie above the airframes, so an accurate box center can have a nonzero error. The final video frame has no corresponding marker sample. The supplied detector used motion-capture-derived training labels and its split is unknown.

Scoring begins after the forecasts and assignments are fixed. On the final pre-gap frame, label a pair only when the two detection centers have distinct, unambiguous nearest projected identities within their own box widths. Keep these labels throughout. For each complete gap, average the Euclidean pixel errors over both tracks and all gap frames. At return, evaluate the prior predictions and the newly assigned centers separately against the original identities. Independently label the returning pair with the same nearest-identity rule for the association test. An assignment is correct if both labels persist, swapped if reversed. The difference between `closure` and `identifiable` counts returns without unique labels. A tie between forecast assignments is counted separately.

## Reading the table

Each run in each camera has equal weight. `intervals` counts distinct time windows after merging runs that share at least one video timestamp, including transitive overlaps. Only the missing frames contribute to these intervals. `scored_intervals` applies the same rule to complete gaps. A single physical encounter can cause several separated gaps. These counts describe one recording and do not provide independent flight replicates.

| Column | Meaning |
| --- | --- |
| `frames`, `longest` | Sum of gap frames across cameras and longest run in frames |
| `ready`, `closed` | Runs initialized from eight detections per aircraft, and runs with a returning pair, counted separately |
| `labeled`, `complete` | Initialized runs with unique starting identities, then valid reference positions throughout the gap |
| `closure`, `identifiable` | Labeled runs with both reference positions at return, then two distinct returning identities |
| `median_minsep_px` | Median over complete runs of the minimum separation of the projected marker centroids |
| `gap`, `prior`, `assigned` | Mean gap error, error immediately before updating at return, and error immediately after updating |
| `n`, `delta_px`, `median_delta_px` | Paired runs for each error measure, mean and median of motion minus hold in pixels |
| `correct`, `swap`, `tie` | First-return identity results on the identifiable pairs |

Across 56,512 camera frames, 512 had a single detection. All 116 runs ended with a returning pair. An uninterrupted two-box history was missing for 51 runs and 13 failed the confidence or interior test. Five more lacked distinct nearby reference identities at initialization. The remaining 47 runs span 46 time windows and 246 gap frames. Motion had a lower gap error in 33 runs. Mean errors were 30.76 pixels for motion and 35.04 for hold. Both identities survived the first return in 46 and 40 runs respectively.

Median minimum projected separation was 315.7 pixels across all scored runs and 21.3 pixels among the nine lasting at least eight frames. Most missing detections therefore give little evidence of a close approach. The separate `outside_illustration` sensitivity removes runs in any camera whose history, gap or first return intersects the [illustrated crossing](real.py) at frames 3654 to 3688 inclusive. This leaves 46 scored runs. Mean gap errors were 30.69 and 34.84 pixels, with 45 and 40 correct associations for motion and hold. The illustration follows one target. This audit evaluates both.

## Reproduction

From this directory run `python -B gaps.py` with Python 3.12 and the [DPJAIT dependencies](../../dpj/requirements.txt) after [preparing the recording](../../gate/flights/README.md). The script checks hashes of the four supplied detection tables, marker file and calibration, and repeats each initialized forecast on the input ending just before the first return. Only [the aggregate table](real_results/gaps.csv) is distributed. The run-level file stays in `internal/`.


