#!/bin/sh
# Milestone 3 sweep: 4 drones, radio models, fly-back-to-report, failures, radio harshness. 8 worlds each.
cd "$(dirname "$0")/.."
B="python3 scripts/batch.py --seeds 0-7 --drones 4"
# (done earlier) $B --comms radio
$B --comms radio --report
$B --comms none --report
for k in 1 2; do
  $B --comms radio --report --fail-k $k
  $B --comms radio --fail-k $k
done
for w in 8 16; do
  $B --comms radio --wall-db $w
  $B --comms radio --report --wall-db $w
done
