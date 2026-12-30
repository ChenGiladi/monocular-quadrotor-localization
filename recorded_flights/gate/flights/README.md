# Four cameras on a new two-aircraft recording

The held-out recording is R04_D2, [DPJAIT v6](https://doi.org/10.5281/zenodo.14748573), acquired in the same laboratory as R01 to R03. The 67 eligible camera windows yield 469 attempted measurements, including one failure to recover a quarter-width mask. Of the 128 candidate observations, 61 lacked an isolated supplied detection with a unique projected marker centroid. The four camera views are repeated observations of one recording. R04 uses 55260362, 56339527, 60881257 and 61016180. The second camera replaces 61920488 in R01 to R03. This recording contains two aircraft in free flight. The tracked markers lie above the airframes. No match to the physical dimensions of either MAV6D aircraft is assumed.

## Repeat the input preparation

Run these commands from this folder with Python 3.12 and assertions enabled. The archive contains one solid block, so extraction also reads the preceding bytes. The first script accepts an existing archive prefix in the earlier DPJAIT cache, checks the exact requested byte ranges, and verifies all selected members by size, CRC and SHA-256. The input source and data license are described by [Rosner et al.](https://doi.org/10.1038/s41597-025-04521-y), Table 3 and Technical Validation, and [DPJAIT v6](https://doi.org/10.5281/zenodo.14748573), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

~~~sh
python -m pip install -r ../../dpj/requirements.txt
python -B fetch.py
python -B prepare.py
python -B verify.py
~~~

The raw files and intermediate data stay in the local `internal/` folder. The scripts produce `selection.csv`, `backgrounds.csv` and `manifest.csv`. The first records attempted observations and exclusions. The second lists the 15 background times for each camera, separate from the test indices. The third gives camera-frame marker centroids in meters, sensor coordinates and window limits in pixels, signed edge contact and mask measurements. Bounds use the inclusive lower and exclusive upper limit. The air column is a compatibility field only. Use recording, seq (camera identifier), idx (video frame), fraction and keep to identify one row.

## Define windows before observing method outputs

Select frame floor((2j + 1)N/64) for j from 0 to 31 in each camera stream of 14,128 frames. The C3D file contains 56,508 timestamps. The final video frame lacks a motion-capture block at the corresponding index. All selected midpoint indices fall within the marker record, so no offset or padding is applied. Each aircraft has five labeled markers. A video frame i at 25 Hz uses motion-capture sample 4i at 100 Hz. Reject nonfinite or invalid marker locations. Average the labeled markers separately for each aircraft, apply the supplied transformation and project using the calibrated lens model.

For each camera and instant, sort the supplied detections by confidence. Select the first interior rectangle containing a unique projected marker centroid. Retain 24 pixels of context unless limited by the sensor. Reject overlaps with another detection or centroid in this window. This step uses reference positions for target identity. The source detector used motion-capture-derived training labels. Its underlying split is unknown. Results are conditional on a supplied isolated window and a same-video offline background.

Each window contributes an unmodified view and both cut directions at 75%, 50% and 25% of the supplied width, rounded up. Remove context on the cut side. Reconstruct the mask from the visible pixels and median background. The absolute grayscale difference threshold is 22 and the morphological opening uses a two-by-two kernel. Require at least 48 pixels and horizontal and vertical spans of at least five pixels between the first and 99th percentiles including a unit pixel width. Retain integer pixel centers within these limits.

For measured contact, count a horizontal extreme within five pixels of the respective visible edge as touching. Subtract the left indicator from the right indicator. If neither or both edges touch, the signed value is zero. The descriptors use this measured sign to orient the mask. The planned cut side, retained fraction, uncut box, camera labels, marker locations and selection reasons are separate metadata.

