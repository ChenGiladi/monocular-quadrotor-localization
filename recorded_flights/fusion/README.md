# Depth and motion when a drone disappears

Does an RGB depth map improve a position derived from the aircraft silhouette? When the drone is hidden by another object, can a short history prevent a false update?

## Which data count

The 46 fitting, 26 background and 41 evaluation flights are disjoint. All share a laboratory. The evaluation flights had already been examined. They are not an external validation set. See [sources and checkpoints](SOURCES.md) and [sequence protocol](track/README.md).

## Start with the same observations

Use the versions and raw-data steps in the parent and gate guides. Recreate gate/measured.csv.gz, background plates and input images. Inside fusion run the following with assertions enabled.

~~~sh
python -B prepare.py
~~~

The first 650 rows contain all seven crops per selected original on each training and evaluation flight, and a separate projected crossing on each test flight. The full array contains 8,011 observations including the compact subset. Never score the full set with a compact fit. Model runners use RGB only. The mask is used downstream. See [fast models](backends/FAST.md), [Jeveration](backends/JEVERATION.md) and [Marigold](backends/MARIGOLD.md).

## From frozen predictions to tables

Use only the keys for which you have complete maps. The examples below show the direct comparison. The local experiment archive already supplies the static descriptors, so the two blend commands can run without RGB or a GPU. Run map_features only to rebuild them. A later call with a different model list replaces that scope's table.

~~~sh
python -B map_features.py da2 dp2 da3s da3m dpt jeveration
python -B blend.py core da2 dp2 da3s da3m dpt jeveration
python -B blend.py full da2 dp2 jeveration
python -B screened.py
python -B extra_pairs.py
~~~

The last two commands need the parent gate manifest, independent readings and the output of the gate evaluation. They use all three full fits. Screened results break down the 271 crossings by agreement on visual interruption. Extra pairs also compare the fusion and depth-only models to uncorrected estimates. The remaining group includes uncertainty and disagreement.

The map-only depth model uses a shared foreground and ray plus aircraft type. The shape model is the earlier fixed correction. Joint adds 13 map measurements to 32 silhouette and camera features. Fusion estimates the benefit of moving toward the joint depth from four flight-held-out folds. Half assigns weight 0.5. Separate is the earlier two-action gate. Each row reports errors in cm. Filter delta to fusion-shape to read one row per model and panel. Negative differences favor the first method. A blank native cell means the output has no direct conversion to meters. Static intervals resample 41 whole flights 20,000 times. Repeated crops contribute within their source image.

## Short sequences and real crossings

Run the preparation, observation and scoring steps in track/README.md, then use the temporal part of backends/FAST.md. Run temporal.py after obtaining the full DA2 and DP2 descriptors and all three sequences of depth maps.

~~~sh
python -B temporal.py da2 dp2 dp2w4
python -B plot.py
~~~

The windowed DP2 run uses the current view with at most three earlier views. It reuses the single-image calibration. Follow the external-estimate commands in track/README.md. Then run `python -B matched_shape.py` inside track to compare the fixed ray and depth models with the same decision rule. For the selected real crossing, use the DPJAIT Python 3.12 environment, the R04_D2 detections and motion capture data, and run `python -B real.py` in track. Then run `python -B gaps.py` to evaluate all camera gaps in this recording. See [identity scoring](track/GAPS.md) for exclusions and denominators. The three versions of a clip share their clean observations. A percentage within 50 cm is computed over all attempts. Uncapped error requires a position. Compare like populations and keep the paired rows for the difference. The unaltered condition measures the cost of rejecting valid observations. The real crossing in track/real.py is a selected example, scored in pixels.

The point models see six images at once. They start at the fourth detected midpoint and predict a 2D point, including when marked invisible. Run points.py cotracker3 and points.py cowtracker2 in the model environment, then score_points.py cotracker3 cowtracker2 in the analysis environment. The scoring reference is a projected center, not a tracked surface landmark. No point-model output enters causal estimation. Use `python -B point_pairs.py` after scoring the two point models and the causal trajectories. This joins all common observations, including predictions marked invisible. The models have different information at prediction time.


## Additional controls

From the parent directory, after the gate evaluation run `python -B fusion/mixtures.py`. Each p sets the frequency of an artificial cut or of a projected crossing. Use systematic and same_flight_cuts for comparisons on the same 20 flights with both kinds of systematic frame. The simulated_cuts rows include all 41.

After the matched analysis, keep the cached features, original and adapted corner outputs, held-group-out fold fits and matched measurements. Run the following from the same parent directory.

~~~sh
python -B fusion/pose_median.py
python -B fusion/pose_refits.py
python -B fusion/overlap.py
~~~

The first command replaces pose depth by a training median separately on each ray. The second refits the three-way pose controls, with raw and clipped depth. Its pair counts can change when requiring one more estimate. The third matches cut side and flight before interpolating errors by the retained projected fraction and range. In results/overlap.csv, session_simplex uses the additional 160 originals and pooled_simplex also uses the earlier 244. For the nearest cut diagnostic, predictions can be outside the interpolation region. The natural-minus-artificial column for a method contrast measures how much the difference between methods changed.


## Reference sensitivity

Use [the reference protocol](REFERENCE.md) for one-record timing shifts, changing the reference point and omitting a motion capture marker. Keep all test predictions fixed.

## Pose on the 41-flight comparison

Use [the controlled pose experiment](POSE41.md). Original pose weights were trained on a partition that contains these intact images. Read complete rows for shared pairs and the all-attempt success percentages for the cost of missing estimates.

