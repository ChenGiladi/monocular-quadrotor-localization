# ETH outdoor flights with image-center labels

[Flights 1 and 2](https://github.com/CenekAlbl/drone-tracking-datasets/tree/2c857c97be71834d0791ae8ee4984ffb62b7680a) provide one outdoor recording each. Camera 3 is the Sony 5N 1920 × 1080 camera in both recordings. The two videos have 4,080 and 4,332 frames at 25 Hz. Li and colleagues describe a Yuneec hexacopter. These flights share an aircraft type and camera configuration. They are separate from the earlier camera 5 test on ETH flight 3.

The reference is the hand-labelled center in the recorded image. The provider supplies intrinsics and trajectories but no reference camera locations or synchronization for these two flights. The outcomes here concern position in the image, in native pixels. The data do not establish 3-D position error, a physical center, or rotation of the body. Missing or indistinct targets may have no usable reference.

## Reproduction

Use Python 3.13 with NumPy, OpenCV, requests and pandas in this directory.

~~~sh
python -B fetch.py
python -B prepare.py
python -B verify.py
~~~

The first command reads the two archived videos, camera calibration and image labels from the pinned source. It verifies each Git blob hash and archive CRC before use and displays SHA-256 digests. The verification command checks both extracted video digests. Keep all recordings and labels at their source or under the local `internal/` directory. The [source license](https://github.com/CenekAlbl/drone-tracking-datasets/blob/2c857c97be71834d0791ae8ee4984ffb62b7680a/LICENSE) applies to provider material.

## Observation protocol

Use every tenth one-based frame index in both videos, starting at 10. For a video of N frames use a fixed grayscale background, the pixelwise median of 15 frames at indices 1 + floor((2i + 1)N/30) for i from 0 to 14. Increment an index by one when it coincides with an evaluation frame. The background can use later frames from the same recording. Its availability is an offline assumption.

Start from the marker-free dark-object detector used on flight 3. Here the search covers the whole sensor. Morphological closing in an 81 × 81 square minus the grayscale image gives dark contrast. Require contrast at least 30 and absolute difference from the reference background at least 22 in 8-bit units. Use eight-connected components of at least eight pixels. Select the largest sum of contrast. The detection is a candidate object. Moving clouds or clutter can also produce candidates.

For a controlled crop require full-view detection at least four pixels wide, two pixels tall and five pixels from each image boundary. Use the full detection only to construct a cut from its width. Keep the left or right portion retaining ceil(f × width) columns at fractions 0.75, 0.50 and 0.25. Retain the entire remaining sensor on the uncut side. Repeat detection from scratch on the remaining image and corresponding part of the background. No manual target window, full-view mask, reference coordinate or crop fraction enters the detector. Compute the center of the tight component box and the features from `ends/contour.py`. Contact at the right boundary has sign +1, left −1, both or neither zero.

Attach labels after all detections. Require an available reference strictly inside the sensor. Keep all crops including missed detections and component changes. Eligibility never tests agreement with the label. A separate full-view match check, if used, conditions on target association and must be reported separately from the unconditional sample.

* `selection.csv` records the sampled frames including unavailable labels and rejected full views, with SHA-256 of the decoded grayscale frame.
* `manifest.csv` contains one intact row and six cut rows per eligible frame. `idx` is the one-based frame ID. Horizontal bounds are [lo, hi). The `keep` column identifies the retained side. `ref_u` and `ref_v` denote manual pixel coordinates. The `returned` field records whether the detector found a component. Empty measurements correspond to a missing component. The shared calibration appears in the final columns.

Repeated crops and nearby video frames are dependent. Report each flight separately. Frame counts do not indicate the number of independent flights.
