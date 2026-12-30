# Recorded flights and controlled image crops

How well can a single camera recover the position of a drone when a crop hides part of it?
The tables report both position error and the number of observations available for comparison.
A lower error on returned estimates can coincide with fewer returned estimates.
Position errors are in centimetres. Each MAV6D flight carries equal weight in the flight summaries.
Counts of views include repeated crops of the same image.

## Read the results

* [Depth and motion during an obstruction](fusion/README.md)
* [When to correct a partial observation](gate/README.md)
* [Matched training and transfer tests](matched/README.md)
* [Position estimates](ends/scores/position.csv), [paired estimates](ends/scores/paired.csv) and [detection coverage](ends/pnp/comparison.csv)
* [Height control](height/scores/summary.csv) and [camera-specific depth control](dpj/outputs/height_check.csv)
* [Initial flights](outputs/summary.csv) and [follow-up flights](outputs/follow_summary.csv)

All commands start inside `recorded_flights/` unless they change directory explicitly.
Run `python -B check_release.py` before regenerating outputs. It verifies the published
checksums and the structure of the aggregate tables with the standard library.
To recompute the numbers, obtain the permitted source data from each provider.
Source videos, images, per-image annotations, predictions and third-party model weights
remain with their providers or must be generated locally. Keep the working data outside
any commit. Generated results can replace the aggregate tables in the working copy.

## Prepare the inputs

Use Python 3.13 for MAV6D. The analysis environment included NumPy 2.2.6, SciPy 1.16.3,
pandas 3.0.1, scikit-learn 1.8.0, Matplotlib 3.10.8 and OpenCV 5.0.0.
Install a PyTorch build appropriate for your hardware for the detector experiments.

~~~sh
python -m pip install numpy==2.2.6 scipy==1.16.3 pandas==3.0.1 scikit-learn==1.8.0 matplotlib==3.10.8 opencv-python==5.0.0.93 requests pillow
~~~

1. Obtain [MAV6D from the dataset provider](https://github.com/WindyLab/MAV6D). Set `MAV6D_ROOT` to its extracted directory
   or place the directory at `inputs/MAV6D_source`. Each of `mavic2/` and `phantom4/`
   should contain `train.txt`, `test.txt`, `JPEGImages/`, `labels/` and `labels_yolo6d/`.
   The MAV6D scripts use `--fetch` to copy the selected files from this local directory.
2. Use the [CTU project](https://mrs.fel.cvut.cz/agile-uav-estimation) for the pose archive.
   Save the original `data_and_runs.tar.gz` as `inputs/internal/data_and_runs.tar.gz`.
   The preparation script checks its SHA-256 digest and the test lists.
3. Obtain the airframe-specific checkpoints from the same project using the
   [reference revision](https://github.com/anonymiros-bot/YOLOv5-6D-Pose/tree/0a24667ae94a4fb0851f7bdfd6bcf1a394f25a1e).
   Save the two `best.pt` files as `ends/pnp/internal/mavic2.pt` and `ends/pnp/internal/phantom4.pt`.
   Verify them against [the source and checkpoint digests](ends/pnp/provenance.json).

## Rebuild the MAV6D observations

~~~sh
python -B prepare_mav.py
python -B rgb/sample_rgb.py --fetch
python -B rgb/background.py --fetch
python -B rgb/background.py --calibration --fetch
python -B select_images.py --fetch
python -B verify_alignment.py --fetch
python -B follow_sample.py --fetch
python -B trial.py
python -B summarize.py
python -B follow_test.py
python -B sensitivity.py
python -B height/mavfresh/prepare.py --fetch
python -B height/mavfresh/evaluate.py
python -B height/mavfresh/check.py
python -B height_score.py --from-images
python -B check_height.py
python -B verify.py
python -B ends/new/prepare.py --fetch
python -B ends/new/evaluate.py
python -B ends/new/check.py
python -B ends/refs.py
python -B ends/extract.py
python -B ends/pnp/evaluate.py
python -B ends/pnp/evaluate.py --unpadded
python -B ends/pnp/evaluate.py --strongest
python -B ends/pnp/check.py --raw
~~~

The separate visual ratings of 236 images require independent annotation. Both
`sensitivity.py` and `verify.py` report when this manual check is skipped.
The depth check in `verify.py` uses the included camera aggregate until it is regenerated.

## Repeat the four-camera analysis

Use a separate Python 3.12 environment for the [DPJAIT dataset](https://doi.org/10.5281/zenodo.14748573)
and see the [data description](https://doi.org/10.1038/s41597-025-04521-y).
The subset downloader needs network access to Zenodo. Follow the dataset's
[CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/) for reuse.

~~~sh
cd dpj
python -m pip install -r requirements.txt
python -B fetch_subset.py
python -B diagnostic.py
python -B verify.py
python -B pixel_check.py
python -B height_check.py
python -B posthoc.py
python -B depth_policy.py
cd ..
python -B ends/dpj/packets.py
python -B ends/dpj/export.py
python -B ends/dpj/verify_masks.py
~~~

Return to the main environment for the combined analysis.

~~~sh
python -B ends/learn.py
python -B ends/paired.py
python -B ends/controls.py
python -B plot_recordings.py
~~~

## Additional controls

The trajectory and image checks use [the pinned drone tracking datasets](https://github.com/CenekAlbl/drone-tracking-datasets/tree/2c857c97be71834d0791ae8ee4984ffb62b7680a).
The simulation and colour controls use the historical simulation revision. Follow that
revision's environment instructions and keep its checkout separate.

~~~sh
cd albl
python -B check_references.py --fetch
python -B fetch_video.py
python -B trial_images.py
python -B score_images.py
python -B audit_scores.py
cd ..
git clone https://github.com/ChenGiladi/monocular-quadrotor-localization.git study
git -C study checkout d764fa6dc59a9403cd0a5c0b1e746912b59ed76e
python -B rgb/pixel_audit.py
python -B rgb/check_splits.py
cd simulation
python -B bearings.py ../study
python -B paired.py ../study
python -B clip.py ../study
python -B branches.py ../study
cd ..
python -B make_crop.py dpj/internal/data/Real_Data/R02_D1 simulation/field
python -B simulation/gate.py study simulation/field
~~~
