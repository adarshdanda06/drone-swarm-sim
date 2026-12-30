#!/bin/sh
# Milestone 2 sweep: team size x coordination, 8 worlds each.
cd "$(dirname "$0")/.."
for n in 1 2 4 6; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect
done
for n in 2 4 6; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --no-coord
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms none
done
