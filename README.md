# Drone swarm search for collapsed buildings (simulation)

A team of small quadrotors flies into a collapsed building, maps it, and hunts for survivors with
thermal cameras. They split the search with an auction, share maps over a radio that concrete
rubble keeps cutting, pass data along through each other, post relay drones to keep a link to
the responders, fly back before their batteries run out, keep going when teammates fail, tell
people from warm debris, and correct their own position drift by matching lidar scans against
the shared map. Everything runs in a small Python simulator built for this project, on
a laptop CPU, so the whole pipeline is readable end to end and 100-mission benchmarks take minutes.

![4 explorers and 2 relay drones, lossy radio, batteries and drift](docs/demo_team.png)

Interactive results: open [docs/dashboard.html](docs/dashboard.html) in a browser.

## Headline results (8 seeded worlds per row, 10-minute missions)

- **Team size:** 4 drones reach 90% coverage in **117 s vs 320 s** for one drone (2.7x), with zero crashes.
- **Search, not just mapping:** steering exploration by what the thermal camera has swept, not
  by what the lidar has mapped, raises victims found from **83% to 94%** for a single drone.
- **Lossy radio:** with 12 dB lost per wall crossed, a "fly back to report" rule cuts the delay
  before the responders hear about a victim from **37 s to 16 s** (and from 41 s to 21 s after a drone fails).
- **Failures:** with **2 of 4 drones lost** mid-mission, the team still covers 99% and reports 95% of victims.
- **Position drift:** without correction, odometry drift wrecks the map (**~80% of mapped walls
  are false**, coverage falls to 53% for one drone and a 4-drone team averages 26 crashes a mission).
  Scan matching keeps position error around **3 cm** and coverage back at 97 to 99%.

- **Who goes where:** a greedy auction that every drone computes on the shared map (no extra
  messages) gets 6 drones to 90% coverage in **101 s vs 118 s** for goal claims (24 worlds).
- **Relays:** posting 2 drones as radio relays cuts the delay before responders hear about a
  victim from **37 s to 8 s**, better than sending a 5th explorer with report trips (12 s).
- **Batteries:** with a turn-back rule that checks the real trip home against what's left in the
  pack, **0 of 4 drones are lost**; flying until empty loses all 4 with 2 to 3 minute packs.
- **People vs warm debris:** requiring a person-shaped heat score cuts false victim reports from
  **3.9 to 0.75 per mission** at the same 92% recall.
- **Scale:** on a building twice the size, going from 2 to 8 drones cuts time to 90% coverage from
  263 s to 134 s; 10 drones add almost nothing (132 s) while radio traffic keeps climbing.
- **Bandwidth:** publishing a map block only when a cell really changed (not on every touch) cuts
  radio traffic by **37%** with identical coverage, and the convergence property tests still pass.
- **Aftershocks:** when new rubble falls mid-mission, a map merge where fresh evidence outvotes old
  cuts the rubble a drone has seen but the team map still calls free from **11% to 4%**, and missions
  with a crash from **12 to 7 of 25**, at 55% more radio traffic (25 buildings).
- **Learned victim prior:** a negative result. Even a prior that knows the exact victim spots doesn't
  find people sooner here, because the route, not the target, sets the pace (details below).

Full tables: [docs/results.md](docs/results.md). How it works: [docs/DESIGN.md](docs/DESIGN.md). Plots: [team size](docs/team_size.png), [radio](docs/comms.png).

## Why a custom simulator

Gazebo/PX4 or Isaac Sim give better physics and rendering, but need a GPU or a heavy ROS install
and make large benchmarks slow. The questions here are about planning, map sharing and
coordination under bad comms, so a fast 2D sim with honest sensor, motion and radio models is
the better tool. A 4-drone, 10-minute mission runs in under a minute of wall time.

## What's modeled

| Part | Model |
|---|---|
| World | 40 m x 30 m building, rooms from a binary space partition, doors, then a "collapse" step: wall breaches, rubble piles, buried doorways, scattered debris. Victims hidden near rubble. Seeded and reproducible. |
| Drone | Fixed-altitude quadrotor outer loop: first-order attitude lag, drag, gusts, 1.5 m/s and 3 m/s^2 limits, 0.2 m body radius, real collision checks. |
| Lidar | 180-beam 2D lidar, 6 m range, 2 cm noise, 2% dropped beams. |
| Thermal camera | 4 m range, needs line of sight, detection chance falls with distance, noisy position. |
| Map | Log-odds occupancy grid (0.2 m cells) plus a "swept by the thermal camera" layer. |
| Planner | Frontier exploration: Dijkstra over a costmap that prefers mid-corridor paths, frontier clusters scored by unswept area x exp(-0.12 x path cost), goal hysteresis, failure blacklisting. Team goals by goal claims or a greedy sequential auction. |
| Control | Pure-pursuit path following with a braking layer from the latest scan; lower id has right of way between drones. |
| Map sharing | Each drone writes only its own layer; layers are cut into 2 m blocks with owner-issued version numbers and synced by anti-entropy gossip, so data can arrive late, twice or relayed and still merge correctly (a CRDT-style design). A block is republished only when a cell moved more than 0.5 in log-odds. |
| Radio | Log-distance path loss plus a fixed loss per wall crossed, packet drops near the edge of the link budget, a base station at the entry, multi-hop relaying through teammates. |
| Failures | Drones can die at any time; teammates notice through missing heartbeats, the dead drone's goals expire, and its unexplored area is picked up again. |
| Localization | Odometry with a wandering velocity bias; correlative scan matching against the fused team map. |
| Battery | Drain grows with speed; turn back while the measured trip home (x1.5) plus a reserve still fits; 45 s pack swap at the entry, then relaunch. |
| Victim reports | The thermal camera outputs id-free warm blobs with a person score; each world adds warm decoys; a report is confirmed after several consistent views, and reports merge across the team. |
| Relays | Chosen drones hover at the farthest point toward the explorers that keeps a solid link (judged with walls on the shared map) back to the base or the relay ahead. |

## Milestones

1. **Single drone (done):** world, sensors, mapping, frontier exploration, metrics, video.
2. **Team with perfect radio (done):** map merging, goal sharing, 1/2/4/6-drone comparison and a coordination ablation.
3. **Bad radio and failures (done):** wall-attenuated radio, gossip relaying, fly-back-to-report, failure recovery.
4. **Position drift (done):** odometry drift and scan matching, alone and with the lossy radio.
5. **Benchmarks and write-up (done):** every result above comes from `scripts/*_sweep.sh` and `scripts/report.py`.
6. **Extensions (done):** auction task allocation, battery limits, victim reports without ids, relay drones,
   tests on every push (GitHub Actions), interactive dashboard, convergence property tests,
   scaling to 10 drones on a bigger building, and a bandwidth cut for map sync.
7. **Learned victim prior (done):** a small NumPy network trained on the drones' own partial maps
   predicts where people are; the planner weights unexplored area by it. Tested on held-out
   buildings against a perfect-knowledge bound.
8. **Aftershocks (done):** new rubble falls mid-mission. A time-aware map merge lets fresh
   evidence outvote old, and drones replan the moment their path (including the way home) is blocked.

## Findings worth talking about

- **Mapping is not searching.** The lidar sees 6 m but the thermal camera only 4 m, so a
  lidar-driven explorer looks into a room from the doorway, calls it mapped, and leaves. Making
  frontiers come from the thermal-sweep layer found 11 percentage points more victims.
- **How drones split the work matters more as the team grows.** Over 24 worlds, telling
  teammates your goal (claims) helps a pair most: 189 s to 152 s to reach 90% coverage. With 6
  drones claims stop helping, but a greedy auction, where every drone runs the same assignment on
  the shared map and so agrees without extra messages, gets 101 s vs 118 s and cuts drone-to-drone
  close calls by about 30%.
- **Reporting has a price.** Fly-back-to-report gets victims to the responders sooner, but
  every trip back costs exploration time (90% coverage at 121 s instead of 107 s). Relays
  avoid the trips: the explorers keep exploring while two hovering drones carry the traffic.
- **Batteries change the whole plan.** With 2-minute packs the team needs about 20 trips home and
  reaches 77% coverage in 10 minutes without losing a drone; drones that ignore the battery cover
  more (88%) but none come back.
- **One view of a warm blob isn't evidence.** Each object is seen dozens of times, so a minimum hit
  count barely matters; the person-likeness score is what separates people from hot debris.
- **Summing evidence assumes the world stands still.** The original map merge adds every drone's
  log-odds, so three old "free" looks outvote one fresh look at new rubble. Storing when each cell
  was last seen, and letting a confident fresh look win, fixed most of it for one extra byte per
  cell sent. Replanning the moment a path is blocked added nothing on top, and with the old merge it
  made things worse (16 vs 12 of 25 missions with a crash), because a drone that replans on a map
  that can't see the rubble just finds a new way into it. Some drones still end up sealed in by new
  rubble (only 64% to 72% of missions get every drone home), which no map fix can solve.
- **Knowing where people are barely helps here, and that's the finding.** A learned prior ranks
  likely spots better than any single hand-made feature (ROC AUC 0.59 vs 0.57), but even an
  oracle that knows the exact victim spots doesn't find people faster: on 24 held-out buildings
  4 drones find half the victims in 68 s with no prior and 76 s with the oracle, and with too
  little time for a big building the oracle gains 0.5 of 14 victims, within noise. A drone only
  learns where a corridor leads by flying it, so the route, not the target, sets the pace. A
  prior would matter with much longer sensor range or a map known in advance.
- **Bugs that taught something** (each was a real failure in testing): lidar pinholes that broke
  corridors; distance transforms that overstate clearance by half a cell (fixing it took crashes
  from ~1 per run to 0); map noise sealing a drone inside a crack (cells it has flown through are
  now always allowed); two drones deadlocked nose to nose (fixed with right of way by id).

## Running it

```
pip install -r requirements.txt               # numpy, scipy, matplotlib, pytest; ffmpeg for MP4
python -m pytest -q tests                     # unit tests (~1 s)
python scripts/run_single.py --seed 1 --video # one drone, one mission
python scripts/demo.py --seed 3 --drones 6 --relays 2 --comms radio --battery 240 --drift --auction
python scripts/batch.py --seeds 0-7 --drones 4 --comms radio --report   # 8 missions in parallel
sh scripts/m2_sweep.sh; sh scripts/m3_sweep.sh; sh scripts/m4_sweep.sh # all benchmarks
sh scripts/alloc_sweep.sh; sh scripts/m6_sweep.sh                       # allocation and extensions
sh scripts/scale_sweep.sh; sh scripts/bw_sweep.sh                        # scaling and bandwidth
python scripts/train_prior.py                 # train the victim prior (swarmsim/models/)
sh scripts/prior_sweep.sh; sh scripts/shock_sweep.sh                     # prior and aftershocks
python scripts/report.py                      # docs/results.md and plots
python scripts/dashboard.py                   # docs/dashboard.html
```

Every run writes `run.json` (config and environment), metrics and per-episode results under
`runs/<id>/`, plus a line in `runs/index.jsonl`.

## Code map

```
swarmsim/world.py         building + collapse generator, ground truth for scoring
swarmsim/dynamics.py      quadrotor outer-loop model and collision checks
swarmsim/sensors.py       lidar and thermal camera (ray marching)
swarmsim/mapping.py       log-odds occupancy grid, thermal sweep layer
swarmsim/teammap.py       per-owner map layers, block versions, anti-entropy sync
swarmsim/comms.py         radio models, link budget through walls, base station
swarmsim/localization.py  odometry drift and scan matching
swarmsim/tracks.py        victim reports from id-free thermal blobs
swarmsim/prior.py         learned victim prior: map features, NumPy MLP, ROC AUC
swarmsim/planning.py      costmap, Dijkstra, frontier clusters, goal scoring, path shortcutting
swarmsim/control.py       path follower with braking
swarmsim/agent.py         one drone: sense -> map -> plan -> act, reporting, failure handling
swarmsim/sim.py           episode loop and metrics
swarmsim/render.py        summary plot and video
```

## Known simplifications

- 2D at a fixed altitude: no flying over rubble, no multiple floors.
- Heading is assumed known; only x and y drift.
- Radio bandwidth is counted but not limited.
- Aftershocks only add rubble; nothing that was blocked opens up.
- Crashes are rare but not zero in the hardest settings (about 2 per mission with doubled drift
  or with 2 drones lost and no report trips); the braking layer only sees what the latest scan
  and teammates' broadcasts show.
