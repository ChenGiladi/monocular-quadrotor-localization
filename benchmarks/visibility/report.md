# Reproduction results

## Simulated position errors

The ray floor is the distance from the true center to a fixed line of sight.
The gap is the floor minus the error of visible parts, on the same detections.
All errors average the frames of each scene, then weight observed scenes equally.

### test

Original floor 9.23 cm. Gap 4.54 cm [3.81, 5.31] across 125 observed scenes.
Clipping retained 1232/1282 eligible frames at all four levels (90 scenes).

| Span kept | Detected | Parts (cm) | Front (cm) | Censored (cm) | Censored minus parts, cm [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 100% | 1282 | 1.80 | 2.08 | 2.32 | 0.52 [-0.05, 1.40] |
| 75% | 1282 | 3.87 | 9.12 | 6.11 | 2.24 [1.49, 3.08] |
| 50% | 1281 | 4.53 | 15.41 | 5.95 | 1.42 [0.50, 2.37] |
| 25% | 1232 | 5.67 | 21.61 | 6.57 | 0.90 [-0.28, 2.00] |

### replica

Original floor 8.47 cm. Gap 4.16 cm [3.59, 4.75] across 158 observed scenes.
Clipping retained 1633/1665 eligible frames at all four levels (120 scenes).

| Span kept | Detected | Parts (cm) | Front (cm) | Censored (cm) | Censored minus parts, cm [95% CI] |
|---:|---:|---:|---:|---:|---:|
| 100% | 1665 | 1.72 | 1.95 | 1.81 | 0.09 [-0.09, 0.32] |
| 75% | 1665 | 3.54 | 8.86 | 5.66 | 2.12 [1.67, 2.58] |
| 50% | 1664 | 4.17 | 15.13 | 5.38 | 1.20 [0.51, 1.83] |
| 25% | 1633 | 5.42 | 21.17 | 5.61 | 0.19 [-0.71, 0.94] |

Positive gaps favor visible parts. Pointwise intervals resample scenes within motion families.
An interval containing zero leaves the direction of the difference unresolved.

## DPJAIT recorded flight R02_D1

Bright overlap: 2/1514. Recovered overlap: 8/1514.
Overlap means at least one selected pixel in the supplied YOLOv5 detection.
This checks agreement with another detector. No physical center error is measured.
