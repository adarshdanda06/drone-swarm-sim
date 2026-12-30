#!/bin/sh
# Radio traffic: publish map blocks on every touch vs only when a cell moved > 0.5 log-odds.
cd "$(dirname "$0")/.."
for n in 2 4 6; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --auction --sync-tol none --name bw-d$n-touch
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --auction --sync-tol 0.5 --name bw-d$n-changed
done
python3 scripts/batch.py --seeds 0-7 --drones 8 --comms perfect --auction --width 60 --height 45 --victims 14 --min-reach 0.2 --t-max 900 --name scale-d8-perfect-changed
