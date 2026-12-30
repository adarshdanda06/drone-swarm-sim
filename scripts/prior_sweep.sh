#!/bin/bash
# Learned victim prior: does steering the search toward likely spots find people sooner?
# Held-out buildings (seeds 3000-3023), never used for training or for picking the weight.
cd "$(dirname "$0")/.."
for d in 2 4; do
  for b in 0 3; do
    python3 scripts/batch.py --seeds 3000-3024 --skip-bad --drones $d --prior $b --name prior-d$d-b$b > /dev/null
  done
done
