# Results

Each row is the mean over 8 seeded worlds (collapse 0.5, 10-minute limit) unless noted.
'Base' is what the responders at the entry actually received over the radio.

## Team size (perfect radio, shared maps + shared goals)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| 1 drone | 98.5% | 98.5% | 93.8% | 93.8% | 320 s (8/8) | 320 s | 0 s | 0 | 4 MB |
| 2 drones | 99.2% | 99.2% | 95.3% | 95.3% | 146 s (8/8) | 146 s | 0 s | 0.125 | 9 MB |
| 4 drones | 99.1% | 99.1% | 95.3% | 95.3% | 117 s (8/8) | 117 s | 0 s | 0 | 30 MB |
| 6 drones | 99.2% | 99.2% | 95.3% | 95.3% | 108 s (8/8) | 108 s | 0 s | 0 | 61 MB |

## Coordination ablation (perfect radio)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| 2 drones, independent, no radio | 99.2% | 12.0% | 96.9% | 0.0% | 235 s (8/8) | n/a | n/a | 0 | 0 MB |
| 2 drones, shared maps only | 99.1% | 99.1% | 98.4% | 98.4% | 196 s (8/8) | 196 s | 0 s | 0 | 10 MB |
| 2 drones, shared maps + goals | 99.2% | 99.2% | 95.3% | 95.3% | 146 s (8/8) | 146 s | 0 s | 0.125 | 9 MB |
| 4 drones, independent, no radio | 99.2% | 30.0% | 98.4% | 23.4% | 176 s (8/8) | 407 s | 223 s | 0 | 0 MB |
| 4 drones, shared maps only | 99.2% | 99.2% | 98.4% | 98.4% | 107 s (8/8) | 107 s | 0 s | 0 | 31 MB |
| 4 drones, shared maps + goals | 99.1% | 99.1% | 95.3% | 95.3% | 117 s (8/8) | 117 s | 0 s | 0 | 30 MB |
| 6 drones, independent, no radio | 99.3% | 30.3% | 98.4% | 23.4% | 148 s (8/8) | 310 s | 217 s | 0 | 0 MB |
| 6 drones, shared maps only | 99.2% | 99.2% | 98.4% | 98.4% | 98 s (8/8) | 98 s | 0 s | 0 | 65 MB |
| 6 drones, shared maps + goals | 99.2% | 99.2% | 95.3% | 95.3% | 108 s (8/8) | 108 s | 0 s | 0 | 61 MB |

## Realistic radio through rubble (4 drones)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| perfect radio | 99.1% | 99.1% | 95.3% | 95.3% | 117 s (8/8) | 117 s | 0 s | 0 | 30 MB |
| radio, explore only | 99.2% | 99.2% | 96.9% | 96.9% | 107 s (8/8) | 175 s | 37 s | 0 | 15 MB |
| radio + fly back to report | 99.2% | 99.2% | 96.9% | 96.9% | 121 s (8/8) | 145 s | 16 s | 0 | 18 MB |
| no radio, fly back to report | 97.3% | 90.0% | 95.3% | 87.5% | 458 s (8/8) | 485 s | 59 s | 0 | 0 MB |

## Drone failures (4 drones, radio)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| no failures | 99.2% | 99.2% | 96.9% | 96.9% | 121 s (8/8) | 145 s | 16 s | 0 | 18 MB |
| 1 fails, explore only | 99.2% | 99.2% | 93.8% | 93.8% | 145 s (8/8) | 239 s | 41 s | 0 | 10 MB |
| 1 fails + report trips | 99.2% | 99.2% | 93.8% | 93.8% | 154 s (8/8) | 189 s | 21 s | 0 | 13 MB |
| 2 fail, explore only | 99.1% | 99.1% | 95.3% | 95.3% | 120 s (8/8) | 255 s | 76 s | 0 | 7 MB |
| 2 fail + report trips | 99.1% | 99.1% | 95.3% | 95.3% | 212 s (8/8) | 287 s | 28 s | 0 | 8 MB |

## Radio harshness, loss per wall (4 drones)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| 8 dB/wall | 99.2% | 99.2% | 95.3% | 95.3% | 109 s (8/8) | 162 s | 22 s | 1 | 16 MB |
| 8 dB/wall, report | 99.1% | 99.1% | 95.3% | 95.3% | 114 s (8/8) | 141 s | 11 s | 0 | 20 MB |
| 12 dB/wall | 99.2% | 99.2% | 96.9% | 96.9% | 107 s (8/8) | 175 s | 37 s | 0 | 15 MB |
| 12 dB/wall, report | 99.2% | 99.2% | 96.9% | 96.9% | 121 s (8/8) | 145 s | 16 s | 0 | 18 MB |
| 16 dB/wall | 99.2% | 99.2% | 96.9% | 96.9% | 105 s (8/8) | 205 s | 54 s | 0 | 13 MB |
| 16 dB/wall, report | 99.2% | 99.2% | 93.8% | 93.8% | 134 s (8/8) | 179 s | 20 s | 0 | 17 MB |

## Position drift (perfect radio unless noted)

| Setup | Coverage | Victims found | Position error (mean / max) | False walls in map | Victim position error | Crashes |
|---|---|---|---|---|---|---|
| 1 drone, exact position | 98.5% | 93.8% | 0.00 / 0.00 m | n/a | 0.00 m | 0 |
| 1 drone, drift, no scan matching | 52.9% | 73.4% | 7.66 / 16.72 m | 79.6% | 3.35 m | 0.125 |
| 1 drone, drift + scan matching | 96.7% | 93.8% | 0.03 / 0.12 m | 3.0% | 0.17 m | 0 |
| 4 drones, exact position | 99.1% | 95.3% | 0.00 / 0.00 m | n/a | 0.00 m | 0 |
| 4 drones, drift, no scan matching | 65.4% | 82.8% | 5.89 / 20.02 m | 75.2% | 2.59 m | 26.125 |
| 4 drones, drift + scan matching | 98.8% | 92.2% | 0.03 / 0.10 m | 1.9% | 0.18 m | 0.125 |
| 4 drones, 2x drift + scan matching | 98.7% | 96.9% | 0.04 / 0.13 m | 3.7% | 0.20 m | 2 |
| 4 drones, radio + report, 2x drift + matching | 98.7% | 95.3% | 0.04 / 0.13 m | 3.6% | 0.21 m | 0.625 |

## Relay drones vs report trips (radio, 12 dB per wall)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| 4 explorers | 99.2% | 99.2% | 96.9% | 96.9% | 107 s (8/8) | 175 s | 37 s | 0 | 15 MB |
| 4 explorers + report trips | 99.2% | 99.2% | 96.9% | 96.9% | 121 s (8/8) | 145 s | 16 s | 0 | 18 MB |
| 5 explorers + report trips | 99.2% | 99.2% | 98.4% | 98.4% | 134 s (8/8) | 157 s | 12 s | 0 | 30 MB |
| 4 explorers + 1 relay | 99.2% | 99.2% | 95.3% | 95.3% | 124 s (8/8) | 169 s | 14 s | 0.125 | 29 MB |
| 4 explorers + 2 relays | 99.2% | 99.2% | 96.9% | 96.9% | 113 s (8/8) | 129 s | 8 s | 0.25 | 47 MB |

## Single-drone search target ablation (16 worlds)

| Setup | Coverage | Base map | Victims found | Victims at base | 90% coverage | Base 90% | Report delay | Crashes | Radio |
|---|---|---|---|---|---|---|---|---|---|
| lidar map frontiers | 91.1% | n/a | 82.8% | n/a | 271 s (13/16) | n/a | n/a | 0 | n/a |
| thermal-sweep frontiers | 98.6% | n/a | 93.8% | n/a | 320 s (16/16) | n/a | n/a | 0 | n/a |

## Battery limits (4 drones, perfect radio, 8 worlds)

With the rule, a drone turns back while the trip home still fits in its pack, gets a fresh pack at the entry (45 s) and relaunches. Without it, drones fly until empty.

| Pack | Coverage, with rule | Drones lost, with rule | Trips home | Coverage, no rule | Drones lost, no rule |
|---|---|---|---|---|---|
| 120 s | 76.5% | 0.0 of 4 | 19.9 | 88.0% | 4.0 of 4 |
| 180 s | 93.7% | 0.0 of 4 | 11.9 | 98.7% | 4.0 of 4 |
| 300 s | 99.2% | 0.0 of 4 | 3.9 | 99.1% | 1.6 of 4 |

## Victim reports without ground-truth ids (4 drones, radio, 8 worlds, 4 warm decoys per world)

| Confirmation rule | Recall at base | Precision at base | False reports per mission |
|---|---|---|---|
| every warm blob counts (1 view, no score check) | 92.2% | 65.6% | 3.88 |
| 3 views, no score check | 92.2% | 65.6% | 3.88 |
| 3 views + person score above 0.55 (default) | 92.2% | 91.3% | 0.75 |

## Scaling (60 m x 45 m building, 14 victims, greedy auction, perfect radio, 8 worlds)

| Drones | 90% coverage | Victims found | Radio traffic | Traffic per drone | Wall time per mission |
|---|---|---|---|---|---|
| 2 | 263 s | 96.4% | 15 MB | 7.7 MB | 61 s |
| 4 | 175 s | 97.3% | 48 MB | 12.1 MB | 102 s |
| 6 | 148 s | 99.1% | 104 MB | 17.4 MB | 150 s |
| 8 | 134 s | 97.3% | 181 MB | 22.6 MB | 207 s |
| 10 | 132 s | 98.2% | 297 MB | 29.7 MB | 277 s |

With the publish threshold, 8 drones on this building send 116 MB (90% coverage in 134 s).

## Radio traffic: publish on every touch vs only real changes (40 m x 30 m, auction, 8 worlds)

| Drones | Traffic, every touch | Traffic, changed > 0.5 | Saved | 90% coverage (touch / changed) |
|---|---|---|---|---|
| 2 | 9.0 MB | 5.6 MB | 38% | 150 s / 150 s |
| 4 | 27.0 MB | 17.1 MB | 37% | 106 s / 106 s |
| 6 | 60.3 MB | 38.4 MB | 36% | 97 s / 97 s |

## Task allocation (24 worlds, perfect radio): time to 90% coverage, mean +- standard error

| Team | Shared maps only | + goal claims | + greedy auction |
|---|---|---|---|
| 2 drones | 189 s +- 13 | 152 s +- 9 | 155 s +- 8 |
| 4 drones | 130 s +- 10 | 121 s +- 8 | 116 s +- 7 |
| 6 drones | 114 s +- 7 | 118 s +- 5 | 101 s +- 5 |

Drone-to-drone close calls (sim steps with two drones under 0.45 m apart), same runs:

| Team | Shared maps only | + goal claims | + greedy auction |
|---|---|---|---|
| 2 drones | 143 | 63 | 71 |
| 4 drones | 720 | 418 | 287 |
| 6 drones | 1700 | 1208 | 880 |

## Learned victim prior (24 held-out buildings, perfect radio): mean +- paired standard error

Seconds until half / three quarters / all of the victims are found. Differences are paired by building.

| Drones | Prior | Half found | 75% found | All found | 90% coverage |
|---|---|---|---|---|---|
| 2 | none | 86 s | 136 s | 220 s | 175 s |
| 2 | learned (weight 3) | 91 s (+5 +- 10) | 137 s (+1 +- 12) | 208 s (-10 +- 16) | 166 s (-9 +- 9) |
| 2 | perfect knowledge (upper bound) | 96 s (+10 +- 8) | 147 s (+12 +- 10) | 223 s (+5 +- 16) | 204 s (+29 +- 11) |
| 4 | none | 68 s | 106 s | 155 s | 123 s |
| 4 | learned (weight 3) | 69 s (+0 +- 4) | 103 s (-3 +- 6) | 150 s (-7 +- 10) | 122 s (-1 +- 6) |
| 4 | perfect knowledge (upper bound) | 76 s (+8 +- 4) | 109 s (+3 +- 7) | 158 s (+1 +- 10) | 144 s (+21 +- 7) |

Big building (60 m x 45 m, 14 victims), 4 drones, only 150 s: not enough time to search it all.

| Prior | Victims found (of 14) | Area searched |
|---|---|---|
| none | 9.54 | 79% |
| learned (weight 1) | 9.31 (-0.23 +- 0.70) | 77% |
| perfect knowledge (weight 1) | 10.00 (+0.46 +- 0.53) | 79% |

13 buildings (the rest of seeds 3000-3015 can't be generated at this size).

Ranking unswept cells near the mapped area on held-out buildings (ROC AUC): learned net 0.59, 'near clutter' feature alone 0.57, 'near obstacles' 0.51, random 0.50.

## Aftershocks (4 drones, perfect radio, 8 rubble piles fall at 90 s and 180 s, 25 buildings)

'Seen but still free' counts surface cells of new rubble that some drone's lidar has seen since they fell, yet the merged team map still calls free at the end (the team had the evidence and ignored it). 'Never re-seen' are the rest: no one flew back past them.

| Setup | Coverage | Victims found | Missions with an impact | Impacts (steps in contact) | Seen but still free | Never re-seen, shown free | All drones home | Radio |
|---|---|---|---|---|---|---|---|---|
| No aftershock | 99.2% | 96.5% | 1 of 25 | 0.04 (0.0) | 0.0 of 0.0 cells (0%) | 0 | 100% | 18 MB |
| Static map merge, replan on timer | 97.1% | 96.0% | 12 of 25 | 0.76 (0.8) | 9.5 of 88.8 cells (11%) | 65 | 60% | 23 MB |
| Static merge + replan when the path is blocked | 95.2% | 92.5% | 16 of 25 | 2.08 (2.7) | 7.2 of 81.9 cells (9%) | 64 | 68% | 21 MB |
| Time-aware merge, replan on timer | 96.7% | 95.5% | 7 of 25 | 0.68 (0.7) | 3.7 of 86.8 cells (4%) | 65 | 72% | 36 MB |
| Time-aware merge + replan when blocked | 95.8% | 93.5% | 7 of 25 | 0.76 (0.8) | 3.6 of 81.3 cells (4%) | 69 | 64% | 35 MB |
