# Bearing transfer to a two-drone recording

How well does a frozen estimator point to a target in another laboratory? R01_D2 is one real DPJAIT recording with two drones and four synchronized cameras. It uses the same laboratory as DPJAIT R02_D1 and R03_D1, separate from MAV6D. The 99 selected camera observations come from 32 time instants in a single recording. Each provides an intact view and six horizontal cuts. Every comparison is conditional on an original target window and a known cut side.

## Rebuild the inputs

Run the following commands from this directory in a Python 3.12 environment. Use the DPJAIT dependency versions to reproduce the mask extraction.

```sh
python -m pip install -r ../../dpj/requirements.txt
python fetch.py
python prepare.py
python verify.py
```

The first script reads the required prefix of the public archive, reusing the neighboring DPJAIT cache if present. It checks all ten members against their archive CRCs and the SHA-256 values in `sources.json`. The next script decodes the selected native frames to `internal/frames/<camera>_<frame>.png` and produces `selection.csv` and `manifest.csv`. Keep the working data in `internal/` locally. The final script independently recomputes the reference transform and image projection, verifies the windows and sample counts, and compares one decoded frame per view with the source.

## Sample and reference

- Select zero-based frame indices floor((2j + 1) × 1866 / 64) for j from 0 to 31 in each 1924 × 1082 video. The video runs at 25 Hz. For frame i, read Vicon sample 4i at 100 Hz and require finite points with valid residuals. In this C3D file, the DronV2 group has four labeled markers and Dron1 has five. Average each group separately. Apply the supplied OpenCV rotation vector and translation and convert millimeters to meters. The ray to that centroid is the reference.
- Test supplied detections in descending confidence order. Require an interior box containing one projected centroid and a 24-pixel context that contains only that centroid and intersects no other detection. Take the first eligible box per camera and instant. Neither estimator enters this decision. Of 128 camera observations, 27 failed the projection test and two failed the overlap test. The remaining 99 contain 61 DronV2 and 38 Dron1 observations. The median distance between box center and projected marker centroid is 20.72 pixels. The markers sit on top of the drones. Their centroid can differ from the center of the airframe.
- Preserve the full box plus 24 pixels of context, clipped to the sensor. For each cut, retain the left or right part of the supplied box, rounding the number of retained columns up. Remove context on the cut side. The original bounds are [x0, x1) by [y0, y1). The visible bounds are [lo, hi) by [y0, y1). All image coordinates refer to the native sensor. The field `side` is +1 for a right-side cut, −1 for a left-side cut and zero for the intact view. The distortion columns d0 through d4 use k1, k2, p1, p2, k3 with k3 set to zero.
- Form an offline median grayscale background from 15 equally spaced frames in the same video, disjoint from the sample. Within each visible window, threshold the absolute difference at 22 gray levels and perform a 2 × 2 morphological opening. Require at least 48 foreground pixels and both 1st to 99th percentile extents of at least five pixels, including half-pixel margins. Compute the silhouette features inside those extents. The `returned` field records mask availability for each case. Two quarter-width masks failed, leaving 691 of 693 cases. Keep all rows for coverage calculations.

The `air` column contains a compatibility key for the MAV6D evaluation code. Physical model identity and dimensions of the DPJAIT drones are unverified. Use angular error relative to the marker ray for transfer. The supplied detector used motion-capture-derived training labels, and its training split is unverified. The experiment measures conditional bearing estimation with offline context.

## Source

[Scientific Data 12, 257 (2025)](https://doi.org/10.1038/s41597-025-04521-y), especially Table 3, Real data and Technical Validation. Videos, calibration, markers and supplied YOLOv5 detections come from [DPJAIT v6](https://doi.org/10.5281/zenodo.14748573) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables here are derived from frame selection, projection, cropping and mask measurements.
