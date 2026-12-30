#!/bin/sh
# Extensions: battery limits, victim reports without ids, relay drones. 8 worlds each, 4 drones.
cd "$(dirname "$0")/.."
B="python3 scripts/batch.py --seeds 0-7"
# battery: pack endurance, with and without the turn-back rule
for e in 120 180 300; do
  $B --drones 4 --comms perfect --battery $e
  $B --drones 4 --comms perfect --battery $e --no-safe-return --no-swap
done
# victim reports: confirmation rule ablation (radio)
$B --drones 4 --comms radio --min-hits 1 --score-th 0
$B --drones 4 --comms radio --min-hits 3 --score-th 0
$B --drones 4 --comms radio --min-hits 3 --score-th 0.55
# relays: 4 explorers + 0/1/2 relays vs 4 explorers with report trips
$B --drones 4 --comms radio --name relay-4e-0r
$B --drones 5 --comms radio --relays 1 --name relay-4e-1r
$B --drones 6 --comms radio --relays 2 --name relay-4e-2r
$B --drones 4 --comms radio --report --name relay-4e-0r-report
$B --drones 5 --comms radio --report --name relay-5e-0r-report
