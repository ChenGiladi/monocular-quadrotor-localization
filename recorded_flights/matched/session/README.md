# Additional RGB frames from the eight shared test flights

This panel checks whether the same crop comparison holds on additional frames from the same flights. The pose archive already covered their timestamps. The new observations come from the same room and acquisition day. Report uncertainty by flight and keep results on earlier frames of these flights separate.

## Reproduce the sample

First run the MAV6D instructions in the [main README](../../README.md) to regenerate
the earlier panel manifests, measurements and session backgrounds. Then run these
commands from the same directory.

~~~sh
python -B matched/session/prepare.py --fetch
python -B matched/session/evaluate.py
python -B matched/session/check.py
python -B matched/session/audit.py --raw
~~~

The first command copies selected JPEGs and pose labels from the local MAV6D directory under `matched/session/internal/raw/`. Omit `--fetch` for offline checks after retrieval. Use Python with assertions enabled. The raw images and pose archive stay with their providers.

## Sampling and eligibility

The eight flights common to the CTU and MAV6D test lists contain 4,955 RGB records. Removing all previously sampled names leaves 4,412. The 543 excluded records comprise the earlier 480 originals and 63 additional pilot images. All 236 projected box crossings were already included in the earlier panel.

Within each flight, sort by numeric filename, then remove prior records. In a list of length n, select zero-based indices floor((2k + 1)n/40) for k from 0 through 19. Selection precedes the eligibility and detection checks. The original CTU indices remain in the output. The script checks the source archive, original test lists, image and label digests, and absence of overlap by image identity and digest with all manifests in `prepare.PANELS`.

All 160 selected originals have a projected box inside the image and an interior foreground detection. Each contributes an intact view and six one-sided crops, leaving 75%, 50% or 25% of the detected width, rounded up, on either side. Repeating foreground extraction yields a component for all 480 pairs. A returned component can include background.

The median interval to the closest earlier RGB sample from the same flight is 0.125 s (range 0.030 to 0.710 s), with 66 of 160 frames closer than 0.1 s. The second pose timestamps fall on 14 April 2022 UTC. All positions and quaternions agree exactly with the matching second pose block. For Phantom 4 flight 03/0311, index 468, the label's first timestamp exceeds the second by 10,309,060 ns. The frame is retained. Matching the archive verifies correspondence without establishing the exact exposure time.

## Outputs

- `manifest.csv` gives flight, zero-based index, source name and JPEG digest. `verified.csv` adds the label digest, timestamp difference in nanoseconds and maximum absolute pose discrepancy.
- `trial.csv` gives the retained side, foreground box, reference center and historical geometric estimates for 1,120 views. Sensor coordinates, dimensions and shifts use pixels. Optical-frame references and axial depth use meters. Ray distances and spatial errors use centimeters. The `low` columns use the earlier lower-quartile width-to-height ratio. The `edge` columns use the median. These historical estimates provide implementation checks. When withholding a session from supervised fitting, estimate calibration parameters on the corresponding fitting data.
- `folds.csv` assigns whole flights to three optional splits. To withhold session 01, 02 or 03, select the corresponding column. Only rows marked `fit` supply adaptation examples. The prior and additional test panels share flights. The folds retain 30, 25 and 37 adaptation flights (431, 344 and 507 originals) and cover 2, 2 and 4 shared test flights (40, 40 and 80 additional originals), respectively. Only Phantom 4 contributes to the first two test folds.

Session numbers group recordings within an airframe. They do not establish simultaneous recordings across airframes. Each airframe and session uses a separate background, the pixelwise median of nine images from flights disjoint from the adaptation and test flights. The raw audit verifies all six backgrounds and estimates image translation by phase correlation. Withholding a session from supervised adaptation leaves its background available and makes no claim about the data seen by pretrained weights.
