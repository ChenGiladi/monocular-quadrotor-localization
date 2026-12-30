# Does matching training crops change which estimator works better?

The answer depends on the amount of aircraft visible. The released pose estimator predicts image corners and fits a three-dimensional box to them. We refit the linear corner outputs, keeping the detector, confidence and selection rule fixed. The second method uses a reference background and learns depth from the remaining silhouette.

| Horizontal width retained | Position error from adapted pose (cm) | From the silhouette (cm) | Complete originals |
|---|---:|---:|---:|
| 100% | 20.12 | 34.04 | 159 |
| 75% | 20.39 | 39.59 | 158 |
| 50% | 46.29 | 49.00 | 157 |
| 25% | 128.94 | 69.90 | 140 |

The table uses 160 additional images from eight familiar test flights. We withheld each acquisition group from both supervised fits. A complete original needs both crop directions and a positive depth from pose. Each flight has equal weight. At half width the 95% paired interval for pose minus silhouette spans −9.55 to +5.09 cm. Adaptation improved the original pose estimate at half width and worsened it on intact images. These tests use fixed cameras and background images from separate donor flights. They do not establish performance in new locations.

## Inspect the results

* [Position and return counts](results/summary.csv). Select panel `session` and fit `omit` for the table above. The suffix `_44` counts individual views within 44 cm including failed views in the denominator. `_cap` clips axial depth on the estimator's own ray. `diff` is adapted pose minus full silhouette in cm. Each interval resamples eight paired flights 20,000 times with seed 301226. `positive` counts flight differences above zero.
* [Controls](results/sensitivity.csv). Check `delta` for the direction of subtraction. `common` requires both the original and adapted pose solutions. `_floor` is the mean distance to the viewing ray in cm. `_along` is the mean square root of position error squared less this distance squared, computed per view. `clock` drops a timestamp mismatch. `subset` removes training misses from both fits. `intact` refits corner outputs on intact originals only.
* [Per-flight means](results/flights.csv), [training-fold losses in squared sensor pixels](results/penalties.csv), [fitted layers](results/layers.csv) and [independent CPU checks](results/layer_audit.csv). The penalty multiplies the squared norm of the weighted design including bias. One value per airframe and fit is selected over four folds of whole flights.
* [Two-drone transfer](results/transfer.csv). `camera=all` pools attempted camera views of one recording. `_n` and `_deg` describe each method's available cases. The last three columns use only complete originals shared by all three estimators. Both airframe assumptions use the same 99 windows. At half width neither has a complete shared pair. Blank entries indicate an undefined mean. The test concerns angles to marker centroids, in degrees, conditional on supplied windows. A returned mask need not be the correct object.

## Natural boundaries and simulation controls

On 235 common unmodified views with projected box crossings, original and adapted pose gave 17.63 and 34.68 cm respectively. The [depth limits and boundary checks](results/controls.csv) use a common set across all five position estimates at each width. The label `origin` rescores the same estimates against the tracked origin. The manually judged subset requires independent ratings in `rgb/visual_crossings.csv` with the columns air, seq, idx and visual. The code retains all projection crossings when ratings are absent. The `visual` subset refers to clearly interrupted targets, excluding absent or ambiguous interruptions. See the [flight differences](results/flight_effects.csv) and [counts of complete camera windows](results/complete.csv).

The [simulation components](simulation/crop.md) and [orientation and size tests](perturb/rotation.md) use the separate frozen benchmark. Their input is the historical simulation checkout.

## Recompute from saved results

With the per-view tables `results/measurements.csv.gz`, `results/angles.csv.gz` and `results/boundary.csv.gz` available, run the following from the parent of `matched/`. The public repository distributes aggregate tables only. The measurements archive also supports an offline replay of these summaries.

~~~sh
python -B matched/summary.py
python -B matched/controls.py
python -B plot_recordings.py
~~~

## Refit from images

Start in the parent of `matched/`. Follow the main recorded-flight instructions through the original and follow-up MAV6D observations, Mavic 2 background estimates, the 14-flight screen, extraction of the original masks, the reference pose runs and the combined depth analysis. This generates the previous sampling manifests and the original predictions used to check the reconstruction. Keep both checkpoint files under `ends/pnp/internal/`. Use a fresh extraction to avoid reusing feature caches across configurations. The reference environment used Python 3.13, PyTorch 2.13.0+cu126 with batches of four, OpenCV 5.0.0, scikit-learn 1.8.0, pandas 3.0.1, SciPy 1.16.3 and NumPy 2.2.6.

~~~sh
python -B matched/session/prepare.py --fetch
python -B matched/session/evaluate.py
python -B matched/session/check.py
python -B matched/session/audit.py --raw
python -B matched/session_masks.py
python -B matched/features.py more later first session natural
python -B matched/train.py
python -B matched/verify_layers.py
python -B matched/score.py
python -B matched/boundary.py
~~~

Prepare [the external data](external/README.md) in the separate DPJAIT environment. Return to the main environment and run the following.

~~~sh
python -B matched/transfer.py
python -B matched/summary.py
python -B matched/controls.py
python -B plot_recordings.py
~~~

The first stage caches selected final-layer activations and projected targets locally. The trained deltas go under `matched/internal/` and do not modify the provider weights. The pose model has 4,454 selected training cells in 4,487 attempted views. GPU rounding and iterative pose fitting may change individual solutions. Compare coverage and errors together. Do not mix the original eight-flight panel (`first`), the extra images from those flights (`session`), and the 14-flight study of mask features.

