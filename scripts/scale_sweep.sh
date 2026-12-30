#!/bin/sh
# Scaling: a building twice the area (60 m x 45 m, 14 victims), 2 to 10 drones, greedy auction.
cd "$(dirname "$0")/.."
for n in 2 4 6 8 10; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms perfect --auction --width 60 --height 45 --victims 14 --min-reach 0.2 --t-max 900 --name scale-d$n-perfect
done
for n in 4 8; do
  python3 scripts/batch.py --seeds 0-7 --drones $n --comms radio --auction --width 60 --height 45 --victims 14 --min-reach 0.2 --t-max 900 --name scale-d$n-radio
done
