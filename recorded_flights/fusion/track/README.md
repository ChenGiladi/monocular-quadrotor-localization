# Causal tracking behind an opaque interior obstruction

The question is whether recent images help estimate the location of a quadrotor when an object blocks it inside the image. The photographs and reference trajectories are from MAV6D. The barriers are rendered. All test flights were used in the earlier single-image evaluation. These comparisons are exploratory, with the same cameras, aircraft and earlier test flights.

## Reproduction

Start in `fusion/track`. Use the package versions and MAV6D and CTU source layout of `../../gate/mav/README.md`. The study also needs `../../gate/measured.csv.gz`, the six background plates and the project modules imported by the scripts. Python assertions must be enabled. The fitting and tracking scripts run on CPU.

~~~sh
python -B prepare.py --fetch
python -B observe.py
python -B track.py --audit
python -B score.py
python -B compare.py --inputs results --dest results
python -B audit.py
~~~

Use `python -B prepare.py` without the fetch option once all source images and labels have been cached. Source images, camera pose labels, masks, model outputs and per-image scores stay under private cache paths. The aggregate tables are under `results/`. A run with `--rank 1` on the observation, tracking, scoring and audit commands uses one central episode per flight and saves its outputs separately. The default is all three sampling rounds.

## Episodes

The earlier 41-flight sample contains 451 systematic images with an interior detection and an interior projected box. Each candidate is the fifth image of a nine-image window, counted in the original ordered per-flight sequence. Require all nine records, all projected corners inside the sensor throughout, and no reference timestamp gap above 120 ms. For each flight take the middle eligible anchor, rounding the list index up at an even split. Then take the remaining eligible anchor farthest by index from any selected anchor, breaking ties toward the earlier image. Repeat once, removing windows that share any frame with selected windows at every step. Of 451 candidates, 18 lack sufficient neighboring frames and 29 more encounter an image boundary. The 404 eligible windows yield 117 nonoverlapping episodes across 41 flights. All 1,053 image names match the source list order. Each selected pose matches the second seven-value pose block of its original source label. Time is elapsed source-label time, independently checked against CTU time. It does not establish image exposure synchronization. The nominal timing control uses only the sample order, at 40 ms per step.

## Intervention

Each nine-frame episode has a clean arm and two modified arms. Frames 1 to 4 are observed before the intervention, frames 5 to 7 receive the obstruction, and frames 8 to 9 restore the same unmodified inputs for recovery. The image remains 1,920 by 1,080 pixels. The pane is fixed over the three modified frames. Eight or more pixels of border remain visible on every side. The narrow post is 650 pixels tall with width equal to 40% of the fourth observed region, limited to 36 through 420 pixels, centered on that detection. The wide panel measures 1,056 by 744 pixels. Its center is snapped to a 240 by 160 pixel grid around the fourth detection. Both positions are clamped to preserve the border. All 117 fourth frames have an interior detection. Opaque BGR colors replace every pixel within the rectangle.

In the calibrated condition the same rendered obstruction is present on the background plate used for subtraction. This assumes its geometry and appearance are available. The blind sensitivity test keeps the donor plate untouched. Both conditions rerun the original largest-component detector. A reported region requires 128 foreground pixels and at least 8 pixels on each axis. A return can be a false detection. Neither the reference position, the unmodified version of a blocked frame, the barrier rectangle nor the scheduled intervention enters the tracker.

Assigned-arm comparisons retain every attempt, including a barrier that misses a moving target. For the achieved-occlusion analysis, compute the fraction of the original foreground support replaced by the barrier. Strict partial requires a fraction strictly between zero and one and overlap with the axis-aligned rectangle of projected corners, without full coverage of that rectangle. Strict total requires full foreground coverage and all eight projected corners inside the pane. These are reproducible geometric and image-based proxies. They do not label individual physical parts. The strict_all3 subset requires the same criterion in each of the three intervention frames. Among 351 attempted frames per arm, the narrow post meets the partial criterion 335 times in 114 episodes. The broad panel meets the total criterion 342 times in 115 episodes. Both subsets cover 41 flights. The three-frame criteria hold in 107 and 113 episodes respectively. Median elapsed times from the fourth observation are 40, 80 and 120 ms.

## Position and tracking

The gate baseline uses the earlier model fitted on the separate 46 training flights. Backgrounds come from 26 disjoint flights. For each returned mask, the selected image coordinate and axial depth use the earlier gate decisions. The metric position is the undistorted camera ray with third component one, multiplied by predicted axial depth. Error is Euclidean distance to the reference 3-D box midpoint.

* **single** uses the current component if it meets the size limits, including spurious components.
* **last** uses the latest such component and only fills missing outputs.
* **hold** also rejects implausible changes from the last trusted observation. Accept a width ratio of 0.65 to 1.6, a height ratio of 0.5 to 2 and a pixel-count ratio of 0.45 to 2. The distance in pixels must be at most max(100, 0.65 times the previous width) plus 850 times the elapsed seconds.
* **motion** uses exactly the hold decisions and depth. For rejected observations, advance the last trusted center at the least-squares velocity of up to four recent trusted centers.
* **flow** uses the same gate and depth. Estimate motion from the median displacement of consistent Lucas-Kanade tracks between consecutive trusted images. Start from up to 100 corners on the previous observed mask. Require a forward error below 20, round-trip error below 1.5 pixels, and at least five points within five pixels of the median displacement. Sum supported displacements and divide by their summed elapsed time over the trusted history. Fall back to the center velocity when no such pair exists. The blind sensitivity excludes flow because calibrated masks would expose the plate.
* **flow_smooth** changes only the depth of flow, using the median of up to three trusted depths.

History expires after 320 ms. A returned observation updates immediately when it passes the test. No scheduled reset tells the tracker that the obstruction has ended. This makes false rejection and delayed recovery measurable. The audit replaces each future suffix with false observations and checks the entire predicted prefix for changes.

## Output interpretation

The summary uses equal flight weight. Each flight contributes the mean of its attempted frames for success rates and the mean of its returned-frame errors where defined. Raw returns and successes are also counted. Availability and success at 25, 50 and 100 cm and 50 pixels are percentages of all attempts. A missing estimate fails every success threshold. The capped score assigns 100 cm to a miss and clips longer errors at 100 cm. The uncapped error is always conditional on a returned position. Paired error differences use only frames on which both methods returned. Each paired interval resamples flights with replacement 10,000 times, preserving the pairing and each flight's full history. Reported differences are method minus comparator. These exploratory intervals describe flight-to-flight variation conditional on this camera setup, fitted model and interventions.

The `during` rows cover frames 5 to 7, `recovery` covers frames 8 to 9, and numbered rows use one-based frame numbers. `recovery.csv` gives success within 50 cm on each recovery frame, either frame and both. The `accepted` column in that table reports at least one update of the shared compatibility gate. It applies to the gated methods. The same per-frame image can have different temporal histories under different arms.

## External depth estimates

Use original pixel coordinates and optical depth in meters. A single-image CSV has columns `view,u,v,z` with zero-based row numbers from `internal/views.csv`. A temporal CSV uses `stream,u,v,z` with zero-based data rows from `internal/streams.csv` in their original order. Omit unavailable rows or leave the estimate missing. Apply any temporal depth model separately to each arm without future frames. The RGB array uses uint8, RGB channel order and 384 by 216 pixels. The mask array stores area-resized weights at 192 by 108 pixels from the full observed 0/255 mask. Empty masks correspond to missing detections.

~~~sh
python -B track.py --external-only --output predictions_depth --external da2_fusion=internal/da2_fusion.csv --external da2_native=internal/da2_native.csv --external dp2_fusion=internal/dp2_fusion.csv --external dp2_native=internal/dp2_native.csv --external dp2w4_fusion=internal/dp2w4_fusion.csv --external dp2w4_native=internal/dp2w4_native.csv
python -B score.py --inputs predictions_depth --dest depth_results
python -B compare.py
python -B audit.py --scores-only --scores depth_results
~~~


## Files and tables

The aggregate tables in `results/` and `depth_results/` use the same layout.

| Table | Unit and key columns |
| --- | --- |
| coverage.csv | Intervention arm. Counts of attempts, projected coverage, measured coverage and strict cases. |
| summary.csv | Backend, arm, phase and method. Attempt and return counts, hit rates, image-plane, depth and 3-D errors. |
| paired.csv | Same keys plus comparator and metric. Common support, means, signed difference, percentile interval and flight counts by sign. |
| flights.csv | Flight means within each arm, phase, method and backend. |
| recovery.csv | Episode hit rates after the obstruction, averaged within each flight then across flights. |
| backend_pairs.csv | Same method and frames under two position estimators or timing conditions. |

The gate backend uses the calibrated plate and actual intervals. The nominal backend changes only the time steps. The blind backend leaves the plate unmodified. `xyz_cm`, `depth_cm` and `ray_cm` are Euclidean 3-D error, absolute optical-depth error and perpendicular distance to the estimated viewing ray, in centimeters. `pixel` is the Euclidean image-plane error in sensor pixels and `angle` is the angle in degrees between the reference and estimated camera rays. Flight identifiers combine airframe and sequence. Raw counts do not carry the flight weights.

## Additional exploratory Kalman control

~~~sh
python -B kalman.py
python -B audit.py --kalman-only
~~~

This separate comparison asks how much a fixed innovation test changes the trade-off between rejecting spurious positions and discarding accurate ones. It uses only the earlier gate observation and elapsed time during inference. The state consists of camera position and velocity. Initialize at the first available observed position with zero velocity. Use a constant-velocity transition with a piecewise-constant random acceleration entering position as half the squared time step and velocity as the time step. Reinitialize after a gap of more than 320 ms.

All three covariance estimates use only the 46 earlier fitting flights and give each flight equal weight. For the measurement matrix R, divide sorted flights cyclically into four groups within each airframe. Estimate optical depth of each of 641 interior images with the intact model trained on the other groups. Average the second moments of the resulting 3-D position residuals. For the initial velocity matrix V and acceleration matrix A, use second moments of consecutive midpoint velocities and midpoint-time acceleration differences in those training trajectories.

The open filter accepts every returned measurement. The gated filter accepts a measurement if the squared innovation, normalized by its predicted covariance, is at most 11.34487 (99th percentile of a chi-squared variable with three degrees of freedom). Neither variant sees occlusion timing or test references. All covariance entries, results and paired intervals are separate in `kalman_results/`. The summary counts rejections of current measurements within 50 cm of the reference and how often the resulting estimate then exceeds 50 cm. Rejected measurements are scored only after prediction.
