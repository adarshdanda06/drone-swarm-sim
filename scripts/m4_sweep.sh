#!/bin/sh
# Milestone 4 sweep: odometry drift with and without scan matching. 8 worlds each.
cd "$(dirname "$0")/.."
for n in 1 4; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --drift --no-match
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --drift
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --drift --bias 0.15
done
python3 scripts/batch.py --seeds 0-7 --drones 4 --comms radio --report --drift --bias 0.15
