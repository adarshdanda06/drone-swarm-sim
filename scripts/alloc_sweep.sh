#!/bin/sh
# Task allocation comparison: shared maps only vs goal claims vs greedy auction, 24 worlds.
cd "$(dirname "$0")/.."
for n in 2 4 6; do
  [ "$n" = 2 ] || python3 scripts/batch.py --seeds 100-123 --drones $n --comms perfect --no-coord --name alloc-d$n-nocoord
  python3 scripts/batch.py --seeds 100-123 --drones $n --comms perfect --name alloc-d$n-claims
  python3 scripts/batch.py --seeds 100-123 --drones $n --comms perfect --auction --name alloc-d$n-auction
done
