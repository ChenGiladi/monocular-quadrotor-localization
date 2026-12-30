# Sensitivity to the reference position

Could the relative errors change if a recorded position belonged to the previous image? Keep every input, decision, prediction and target identity fixed. Change only the reference used for scoring. These scenarios probe the size of a change in the reference. They do not estimate an actual timing error or provide uncertainty bounds for the tracking system, camera calibration or marker placement.

## MAV6D

The [four-width evaluation](../gate/README.md) uses 451 images and 3,157 views from 41 flights. Fit the original rule once on the 46 fitting flights. Generate all predictions before applying a reference change. Average Euclidean 3-D errors over the two cut directions at each reduced width, then the four widths including the intact image, images in each flight and the flights. Use the previous or next pose in the same flight, rotating the box midpoint offset with the corresponding attitude. The earlier pose exists for all 451 images, the later for 450. The origin scenario evaluates the tracked pose origin at the recorded time. This changes the target point by 5.68 cm for Phantom 4 and 9.24 cm for Mavic 2 under the box convention used here.

| Error difference in cm | Recorded | Previous pose | Pose origin |
| --- | ---: | ---: | ---: |
| Selective minus both corrections | −0.511 | −0.503 | −0.518 |
| Depth correction alone minus neither | −25.072 | −25.162 | −24.147 |

The earlier reference is a median 39.95 ms away, moving the projected midpoint by a median 13.67 pixels and the 3-D midpoint by 3.77 cm. The elapsed time comes from the individual pose records. Zheng et al., Section III.B, describe image-arrival alignment and camera calibration by marker reprojection. Table I of the CTU evaluation gives a 40 ms sample period. Neither provides a measured exposure-to-pose error distribution for these flights.

Two geometry checks give the change in reference alone. The [original crossings](overlap.py) have 144 earlier and 146 later records among the 147 common returns. The [tracking episodes](track/README.md) contribute 936 consecutive pairs within the 117 nine-frame sequences.

## DPJAIT

For [R04_D2](../gate/flights/README.md) retain all 67 camera windows. Separately retain both tracks from the 47 [eligible detection gaps](track/GAPS.md) spanning 246 camera frames. Index the 100 Hz marker records at four times the zero-based 25 Hz frame index. Shift by one marker sample (10 ms) or one video frame (40 ms) in either direction. As a separate check at the recorded time, omit each of the five labeled markers in turn, average the remaining four 3-D positions and project the new centroid through the calibrated lens.

Only the gap panel scores predictions. Average errors over omissions where applicable, then over both tracks and all frames in each run, then across runs. The motion minus hold difference is −4.29 pixels at recorded times, −2.64 and −5.71 pixels one video frame earlier and later, and −4.28 pixels across the five marker omissions. The four cameras view one recording. These descriptive checks keep the original identity labels. [Rosner et al.](https://doi.org/10.1038/s41597-025-04521-y), pp. 3 and 5, describe the extrinsic calibration and synchronization. Table 4 reports triangulation errors against the reference. It does not quantify the uncertainty of the reference itself.

## Reproduction and table fields

From the analysis root, run `python -B fusion/reference_shift.py --prepare-dpj` with the Python 3.12 [DPJAIT dependencies](../dpj/requirements.txt), the calibrated recording and supplied detections. Then run `python -B fusion/reference_shift.py` in the gate environment with the CTU archive, matched boundary results and tracking manifest available. The second command also requires the gate measurements and the original gate and gap summary tables.

To replay without raw recordings, use `python -B fusion/reference_shift.py --cached` with the two local files `fusion/internal/reference_mav.csv.gz` and `fusion/internal/reference_dpj.npz`. Keep these derived inputs private. The script checks baseline errors against both original summaries. The [aggregate CSV](results/reference_shift.csv) contains the following fields.

* `eligible` and `n` give the original count and the count with the required references. `attempts` counts evaluated views on MAV6D and gap frames on DPJAIT. `positions` counts individual displacements including the five omissions in the marker check.
* `median`, `p95` and `max` describe absolute time differences, 3-D displacement in centimeters and image displacement in native pixels. They are unweighted summaries over positions.
* `difference` is method minus control in the specified unit. `original_difference` uses the recorded reference on the identical subset. `change` subtracts that original difference. Negative differences favor the method. `wins` counts flights or camera runs favoring the method.
* `lo`, `hi` and the corresponding change columns are pointwise 95% paired percentile intervals over whole MAV6D flights, with 20,000 draws and seed 301226. The intervals describe flight variation conditional on each scenario.

