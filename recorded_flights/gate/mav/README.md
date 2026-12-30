# MAV6D transfer across flights

The evaluation asks whether a correction fitted on other flights can help on additional images. The 41 sequences contributed only background frames to earlier analyses. The test images are distinct from those earlier images and every sample in the preceding panels. We replaced all background plates before fitting the new rule. The original MAV6D and the repackaged CTU lists both place these 41 sequences on the training side. The test is independent of the new rule's fit by flight. It is not an independent acquisition site, day or held-out test of pretrained weights.

## Reconstruct the sample

Start in the parent directory of `gate`. Use the MAV6D and CTU files and earlier manifests described in the main instructions. Both train lists must be present in `rgb/internal/raw/{air}/train.txt`. Both test lists must be available through `sample_rgb.RAW`. Regenerate all prior panels, including the 160 additional shared-test images, before selecting new material.

~~~sh
python -B gate/mav/prepare.py --fetch
python -B gate/mav/audit.py
~~~

After source retrieval the preparation command also works without `--fetch`. It verifies the CTU archive, the four source split lists, the pose label of each image and SHA-256 separation across all prior image manifests. Do not disable Python assertions. The table-only audit needs the earlier manifests and new derived tables. It repeats geometry and grouping checks without a source download. It compares SHA-256 image digests with 1,693 distinct prior manifest images, two separate source checks and nine previously cached candidate background frames.

## Separation and selection

Use both aircraft type and flight identifier to identify a trajectory. The 46 preceding adaptation flights are disjoint from the 41 evaluation flights and 26 background flights. The evaluation consists of 20 Mavic 2 and 21 Phantom 4 trajectories. The six aircraft-by-group counts are 2, 9, 9 for Mavic 2 and 9, 9, 3 for Phantom 4. The groups have the same nominal camera calibration.

Sort each flight's unique source filenames by numeric stem. Exclude all earlier image names and the first original test filename per airframe used for a separate source check. In the remaining ordered list of length n, take positions floor((2j+1)n/(2m)) for j from 0 through m−1, with m = 12. Of these 492 systematic images, 40 across 20 flights have at least one projected 3-D box corner outside the sensor. In the remaining frames with a projected crossing, repeat the same selection with m equal to the lesser of eight and the number available. This gives another 231 images. All 41 flights have at least one projected crossing in the combined set. Keep the systematic and enriched samples separate. A projected crossing does not establish a visible interruption of the aircraft.

The six background plates use fresh images from 20 previous calibration flights and six other, previously assessed Mavic 2 flights. Within each aircraft and session, divide nine images as evenly as possible among sorted donor sequences, assigning any remainder to earlier sequences. Use the same midpoint selection after all prior filenames are removed. The median is per pixel and color channel. The donor counts by group are 1, 5, 5 flights for Mavic 2 and 8, 5, 2 for Phantom 4. Background images contain an aircraft. The median may preserve some of it.

## Outputs

* `manifest.csv` contains 723 distinct test records. The field `uniform` equals one for systematic samples, and `cross` indicates a projected crossing of any frame edge. `donors.csv` contains 54 separate input records. `idx` is the original CTU index before exclusions.
* `tx,ty,tz` in meters and `qx,qy,qz,qw` describe the tracked origin and rotation in the motion-capture coordinate system. The second pose block in the provider label is matched against the CTU pose. `dt_labels` is the first timestamp less the second in nanoseconds. Correspondence of these records does not establish exact exposure synchronization.
* `ref_x,ref_y,ref_z` give the 3-D box midpoint in optical coordinates, in meters. Use this reference only to score positions. Projection and sampling labels must never enter the correction decision.
* The source images and labels remain local in `internal/raw/`. The six background plates are `internal/bg_{air}_{session}.png`.

