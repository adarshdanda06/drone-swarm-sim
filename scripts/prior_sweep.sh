#!/bin/bash
# Learned victim prior: does steering the search toward likely spots find people sooner?
# Held-out buildings (seeds 3000-3023), never used for training or for picking the weight.
cd "$(dirname "$0")/.."
for d in 2 4; do
  for b in 0 3; do
    python3 scripts/batch.py --seeds 3000-3024 --skip-bad --drones $d --prior $b --name prior-d$d-b$b > /dev/null
  done
done
# upper bound: a prior that knows exactly where the victims are
for d in 2 4; do
  python3 scripts/batch.py --seeds 3000-3024 --skip-bad --drones $d --prior 3 --oracle-prior --name prior-d$d-b3-oracle > /dev/null
done
# where a prior should matter: a big building and too little time to search all of it
B="--seeds 3000-3015 --skip-bad --drones 4 --auction --width 60 --height 45 --victims 14 --min-reach 0.2 --t-max 150"
python3 scripts/batch.py $B --name tight-d4-b0 > /dev/null
python3 scripts/batch.py $B --prior 1 --name tight-d4-b1 > /dev/null
python3 scripts/batch.py $B --prior 1 --oracle-prior --name tight-d4-b1-oracle > /dev/null
