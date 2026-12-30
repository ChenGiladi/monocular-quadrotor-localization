# Which error changes when a target is cropped?

The ray through the median bright pixel can miss the center even when the entire target is in frame. Each crop therefore has the same uncut frame as a control. The table compares the measured position, its direction and the error along that direction. All distances are in centimeters.

## Reproduce the table

Use the released [simulation repository at d764fa6](https://github.com/ChenGiladi/monocular-quadrotor-localization/tree/d764fa6dc59a9403cd0a5c0b1e746912b59ed76e). Run the following commands in this directory with a fresh Python 3.13 environment. The last command replaces `crop_components.csv` beside the script. The repository can also be supplied as an existing local path.

~~~sh
git clone https://github.com/ChenGiladi/monocular-quadrotor-localization.git ../../../study
git -C ../../../study checkout d764fa6dc59a9403cd0a5c0b1e746912b59ed76e
python -m pip install numpy==2.2.6 scipy==1.16.3 opencv-python-headless==5.0.0.93 scikit-learn==1.8.0
python -B crop_components.py ../../../study
~~~

All simulation inputs come from this revision. The script verifies the training and assessment arrays and saved assessment results against the release hashes. It refits the two regressors that use mask geometry and the effective-width control on 1,556 original detections in 64 training scenes. The geometric methods use the released observer. Before reporting the cropped results the script checks all 13 estimators against the archived uncut positions to within 0.0000001 m. The two regressors that use a dense depth map are excluded at every span because the released depth summaries are for the original images only.

## Match the frames

The nominal cohort (`test`) contains 1,282 fully contained detections. The follow-up (`replica`) contains 1,665. For each frame, remove columns on the right if the target center's optical X coordinate is nonnegative, and on the left otherwise. Keep the inner 75%, 50% or 25% of the original recovered component's horizontal span, rounding the retained column count up. Shift the principal point by the number of discarded left columns. Rerun detection and estimation with the cropped image and adjusted intrinsics. The reference position determines eligibility, cut side and scoring.

The comparison keeps all four views of a frame together. There are 1,232 common frames in 90 nominal scenes and 1,633 in 120 follow-up scenes. Each scene has equal weight after averaging its frames. The 95% percentile intervals use 10,000 paired bootstrap draws of whole scenes within each of four motion families, with NumPy seed 25904. A single set of draws per cohort preserves the pairing across levels and methods. The intervals are pointwise.

## Read the columns

For a true position p, an estimate q and the unit vector u in the direction of q, `ray` is the distance from p to its projection onto u. All projected distances from the camera are positive. The absolute difference between the length of q and the scalar projection of p is `abs_along`. The Euclidean distance between p and q is `position`. Their squares satisfy the Pythagorean identity per observation. The means of the three distances generally do not.

* `mean` gives the scene average at each `span_pct`. The suffixes `low` and `high` give its confidence limits.
* `change` subtracts the same estimator's intact value, paired by scene and frame. Negative values indicate a decrease from intact.
* `gap` subtracts visible parts at the same span. Negative values favor the named estimator for that component. Both changes and gaps have their own paired confidence limits.

The method `support` denotes visible parts, `box_censored` the censored envelope, `face_width` the isolated front, `geometry` the geometry-only depth tree and `shadow_tree` the two-mask position regressor. The remaining geometric controls retain their names from the simulation repository. The `bright_floor` row places the point at its optimal range on the bright median ray using the reference center. Its along-ray error is zero by construction. Its position gap compares this ideal bound with the actual visible-parts position error.
