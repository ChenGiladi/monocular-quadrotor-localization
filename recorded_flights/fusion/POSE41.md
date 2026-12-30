# Frozen pose estimates on 41 training-split flights

The released YOLOv5-6D model had lower mean 3-D position error on intact images and at 75% width. The two silhouette estimates had lower means at half and quarter width. At half width, the 95% interval for clipped pose minus selective correction includes zero.

**All 41 flights belong to the training partitions of MAV6D and the CTU pose release.** The source training lists include all 227 Mavic 2 and 224 Phantom 4 photographs. Whether the checkpoint optimizer used each photograph is unknown. The 41 flights are separate from the 46 used to fit the silhouette rules and set depth limits. This exploratory control cannot estimate pose performance on unseen flights.

## Common returns

Each row compares the same views across all four methods. Values are mean Euclidean errors in centimetres for the aircraft's 3-D box midpoint. The last column gives clipped pose minus selective correction with a pointwise 95% interval from 20,000 paired whole-flight bootstrap draws, seed 301226. All rows include 41 flights.

| Retained width | Complete originals | Original pose | Clipped pose | Shape | Selective | Difference [95% interval] |
|---|---:|---:|---:|---:|---:|---:|
| 100% | 451 | 11.60 | 11.63 | 28.44 | 26.83 | −15.20 [−20.41, −10.80] |
| 75% | 449 | 22.05 | 20.95 | 33.82 | 32.84 | −11.89 [−17.19, −7.01] |
| 50% | 444 | 67.00 | 51.17 | 44.73 | 44.28 | 6.89 [−0.67, 14.18] |
| 25% | 398 | 184.02 | 122.02 | 67.18 | 67.93 | 54.08 [43.43, 64.01] |
| Equal widths | 398 | 70.69 | 51.06 | 43.53 | 42.83 | 8.23 [2.33, 13.62] |

In [pose_41.csv](results/pose_41.csv), `sample=complete` requires a valid pose for both retained sides of a cut, or the single intact view at 100%. The balanced row requires all seven views for the same original. Directions, four widths, original photographs and flights receive equal weight at successive levels. The balanced comparison uses 2,786 views. Its denominator differs from the main silhouette study on 451 originals.

The `available` rows retain every common return, including a single surviving direction. Within each width and flight, average the available sides of each original, then the originals. The balanced sensitivity averages the four width means within a flight, then the flights. On 3,093 common returns the four means were 70.70, 51.40, 42.98 and 42.43 cm.

## Success on every attempt

The detector missed 25 views. All 3,132 detections yielded finite solutions, of which 39 were behind the camera. Both pose methods returned 3,093 positive-depth positions out of 3,157 attempts. The valid counts at 100%, 75%, 50% and 25% width were 451/451, 900/902, 895/902 and 847/902. Both silhouette methods returned positions on every attempt.

| All-attempt success | Original pose | Clipped pose | Shape | Selective |
|---|---:|---:|---:|---:|
| Within 44 cm | 59.32% | 61.46% | 66.01% | 66.81% |
| Within 50 cm | 61.42% | 63.55% | 70.83% | 71.88% |

The `within_44_pct` and `within_50_pct` fields include equality at the threshold and count an unavailable estimate as a failure. The same weighting applies as for the complete comparisons, using all 451 originals. The `_count` and `_pooled_pct` fields give unweighted totals and percentages of attempted views. The success fields repeat across the two common-return samples because their denominators include all attempts.

## Procedure

The [frozen CTU adapter](../ends/pnp/network.py) uses the original candidate-selection rule. Each source JPEG supplies an intact view and both cut directions at three widths using the [gate geometry](../gate/measure.py). Removed columns receive intensity 114 before bilinear resizing to 640 × 360 and centring on a 640 × 640 canvas. The detector receives only these RGB pixels. Eight corners, iterative PnP and Levenberg–Marquardt refinement give the box midpoint. The maximum difference between the 451 intact positions and the earlier intact inference was below 0.001 cm.

Clipping preserves the estimated viewing ray and limits positive axial depth to the 5th and 95th percentiles of 641 intact fitting originals by aircraft type. The bounds in metres were 1.7191 to 4.4781 for Mavic 2 and 2.0308 to 4.8528 for Phantom 4. Shape applies both silhouette corrections (`always`). Selective uses the existing two decisions (`gate`). The released pose checkpoints and the silhouette rules remained fixed.

## Replay

Run from the parent of `fusion/` with Python assertions enabled. The compact replay reads `fusion/internal/pose41/views.csv.gz` and `gate/results/mav.csv`. The public tree contains the aggregate results and code. Regenerate per-view inputs from source before running the summary on a new checkout.

~~~sh
python -B fusion/pose_41.py summary
~~~

To score from the original images, follow the [gate instructions](../gate/README.md) through measurement, evaluation and intact pose inference. Obtain the two [released checkpoints](../ends/pnp/provenance.json) under `ends/pnp/internal/`. Use a fresh `fusion/internal/pose41/` directory. The inference run used Python 3.12, PyTorch 2.11.0+cu128, NumPy 2.4.3, OpenCV 4.13.0, a GeForce RTX 4070 Ti, float32 and batches of four. Scoring used the gate analysis environment with OpenCV 5.0.0.

~~~sh
python -B fusion/pose_41.py prepare
python -B fusion/pose_41.py infer --device cuda
python -B fusion/pose_41.py score
~~~

Preparation checks membership in the training lists and verifies each JPEG against the MAV6D manifest. It stores the images and crop coordinates in `inputs.zip` without reference positions. Inference checks the adapter and checkpoint hashes and writes `corners.npz`. Scoring rechecks the input order, solves PnP and joins the per-view silhouette errors on aircraft, flight, frame, fraction and retained side. It verifies the unfiltered means against the gate results before writing `views.csv.gz` and the aggregate CSV. Use `--device cpu` to run the detector on the CPU. Small numerical changes in predictions can change individual iterative pose solutions.


