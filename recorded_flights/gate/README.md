# When should a cropped view change a position estimate?

A narrow silhouette can indicate a distant aircraft or a missing part. The rule estimates the likely benefit of two changes separately. The first moves the horizontal center toward a contacted edge. The second switches from a depth regressor trained on complete targets to one trained on complete and cropped views. Both use only measurements available after the cut. Known camera calibration, a fixed background and the aircraft type are needed for the metric test.

On 41 additional flights, selective correction averaged 42.94 cm compared with 68.76 cm without changes and 43.45 cm for both changes. The paired difference from always correcting was −0.51 cm (95% interval −1.36 to 0.29 cm). The result does not establish an advantage over both controls. With one quarter of the width left, the rule gave 67.93 cm versus 67.09 cm for both corrections.

## Reading the tables

* [Position comparisons](results/mav.csv) give mean Euclidean error in centimeters. Use panel `balanced`, group `all` and baseline `always` or `never` for the two planned tests. A negative `diff` favors the selective rule. The columns `lo` and `hi` bound a pointwise 95% whole-flight bootstrap interval. `only_z` changes depth alone and `only_u` moves only the center. `ratio_rule` changes both if there is horizontal contact and the visible width is less than the height. `oracle` uses the per-view reference and cannot be deployed.
* [Decision outcomes](results/diagnostics.csv) exclude zero changes from the candidate count. [Position changes](results/position_actions.csv) measure each decision's effect on 3-D error with the other component held at its chosen value. [Contact alone](results/contact.csv) is an exploratory comparator that applies both changes whenever there is one-sided horizontal contact. Its contrast also subtracts the comparator from the selective error.
* [Flight means](results/by_flight.csv), [coverage](results/coverage.csv) and [actions](results/decisions.csv) separate policy errors from switches. The two action fractions in the flight summaries have equal flight weights. The decision table counts individual attempts. For example, `avoided` counts decisions to leave a measurement unchanged when switching would increase the corresponding loss. Ties include zero moves. Horizontal losses use fractions of visible height. Depth losses are in cm. Bearing columns ending in `_deg` use degrees.
* The primary sample has four equally weighted widths. We average directions, widths, images and flights in that order. The `systematic` row uses unmodified samples, including projected crossings. The `projected` row pools the systematic crossings and extra candidates. These rows overlap. A projected box crossing need not imply visible interruption of the aircraft.
* [Other cameras](results/transfer.csv) test the silhouette direction decision only. Each row is one recording and one retained width. `mid`, `edge` and `gate` mean the visible midpoint, the fixed aspect correction and the chosen coordinate. `_px` gives distance in native pixels to a manual center or projected marker centroid. `_rel` divides this distance by measured height. Both directions must return masks. We give equal weight to available camera observations within a timestamp and then to timestamps. [Association check](results/association.csv) restricts the outdoor sample to full views initially within 24 pixels of the label, retaining crop failures in the coverage analysis.
* The [corner-model comparison](results/pose.csv) concerns eight previously studied flights, where initial and refitted candidates must have positive depth. [Additional unmodified photographs](results/pose_boundary.csv) compare the rule trained only with controlled cuts and intact originals to a second fit with 89 natural boundary examples. These 41 flights appear in the training partition of the released detector. They are held out from the new selector. The silhouette test is independent of that detector.
 
## Refit without acquiring images

Start one level above this directory. For the plot install Matplotlib. The analysis environment used Python 3.13, NumPy 2.2.6, pandas 3.0.1, OpenCV 5.0.0, SciPy 1.16.3 and scikit-learn 1.8.0. Set up the environment in the parent README. The measurements archive includes per-view inputs. The public tree omits per-view inputs and includes aggregate results and the code for regenerating the inputs. PyTorch and the original checkpoints are needed only to repeat the image-level pose inference.

~~~sh
python -B gate/evaluate.py
python -B gate/checks.py
python -B gate/pose.py
python -B gate/pose_boundary.py --compare
python -B gate/plot.py
~~~

## Regenerate from the source images

Use a fresh directory. Reproduce the earlier [matched training experiment](../matched/README.md) including the original catalogs, additional eight-flight sample and cached activations. Follow the [MAV6D](mav/README.md), [outdoor](other/README.md) and [two-aircraft](flights/README.md) instructions to acquire each source and rebuild its measurements. Run the following from the parent of `gate/` in the main analysis environment.

~~~sh
python -B gate/measure.py
python -B gate/pose.py --from-cells
python -B gate/pose_boundary.py --fit --test --compare
python -B gate/evaluate.py
python -B gate/checks.py
python -B gate/plot.py
~~~

The 46 fitting flights, 26 background donors and 41 test flights are disjoint for the silhouette analysis. The last group had contributed backgrounds to the earlier study. All six plates were rebuilt. Four-fold predictions used to train the decisions exclude each fitting flight from its candidate models. The known side used to generate each intervention and the reference positions are unavailable to the predictor. The new outputs use the original optical center convention, an equal-flight mean and 20,000 paired draws with seed 301226. Only the balanced panel was designated primary. The unmodified crossings, the outdoor association check and the extra corner-model fit are diagnostic. Different reference conventions preclude averaging errors across datasets.

## Additional diagnostic comparisons

[Depth controls](results/controls.csv) hold the viewing ray fixed. Each contrast gives the comparator error minus the crop-trained error on that ray in cm. [Position components](results/decomposition.csv) separate distance to the ray from absolute error along it. Run `python -B gate/controls.py` after evaluation.

[Visibility](results/visibility.csv) and [agreement](results/agreement.csv) use two visual classifications of the 271 projected crossings. These are two independent runs of a vision-language model with different image orders, blind to predictions. Both saw downsampled full frames. They do not constitute human annotation or calibrated ground truth. To display the same panels offline, run `python -B gate/visibility.py --sheets` after obtaining the MAV6D images. Each panel has twelve numbered frames except the last (seven). A positive requires the frame boundary to interrupt the body, arm, motor housing or landing gear. Blades alone do not count. Use Y, N and U for yes, no and uncertain. The study measurements archive contains the original two readings in `gate/readings.csv`. To generate separate readings use one CSV row per sheet with columns `sheet,R,S` and one uninterrupted letter string per display order. The archived panel scores are only reproducible with the original readings.

Run `python -B gate/visibility.py` after `gate/evaluate.py` and pose inference. The reported `diff` is selective minus both in cm. `err0` and `err1` use the released and adapted corner models for context. These test flights are on the training side of the released model. The screen and depth controls are exploratory. They did not change any fitted rule or the primary comparison.

