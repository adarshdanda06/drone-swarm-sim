# Drone swarm search of collapsed buildings (simulation only)

A small, readable simulator where quadrotor drones explore a rubble-filled building,
map it, and find victims. Plain Python, NumPy and SciPy, so it runs on a laptop CPU.
No real drones.

## What's inside
- `swarmsim/world.py` rubble building generator with ground truth and victims
- `swarmsim/dynamics.py` planar quadrotor motion model at fixed altitude
- `swarmsim/sensors.py` 2D lidar and a line-of-sight thermal victim detector
- `swarmsim/mapping.py` log-odds occupancy grid each drone builds
- `swarmsim/planning.py` frontier detection, goal choice, shortest paths
- `swarmsim/control.py` path following with a braking safety layer
- `swarmsim/agent.py` one drone: sense, map, plan, act
- `swarmsim/sim.py` runs an episode and records metrics
- `swarmsim/render.py` summary plot and MP4 of an episode
- `runs/` every run's config, metrics, time series and plot; `runs/index.jsonl` lists them

## Run
    pip install numpy scipy matplotlib imageio imageio-ffmpeg
    python scripts/run_single.py --seed 0 --collapse 0.5 --video

## Status
Milestone 1 (one drone, one world) is in progress. Multi-drone coordination comes next.
