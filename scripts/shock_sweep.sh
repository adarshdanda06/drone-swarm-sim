#!/bin/bash
# Aftershocks: 8 rubble piles fall at 90 s and again at 180 s. Which parts of the dynamic-world
# support matter? Static map merge vs time-aware merge, with and without replanning on a blocked path.
cd "$(dirname "$0")/.."
S="--seeds 0-24 --skip-bad --drones 4 --aftershock 90,180 --piles 8"
python3 scripts/batch.py $S --static-map --no-replan-block --name shock-d4-static-noblock > /dev/null
python3 scripts/batch.py $S --static-map --name shock-d4-static-block > /dev/null
python3 scripts/batch.py $S --no-replan-block --name shock-d4-recent-noblock > /dev/null
python3 scripts/batch.py $S --name shock-d4-recent-block > /dev/null
python3 scripts/batch.py --seeds 0-24 --skip-bad --drones 4 --name shock-d4-none > /dev/null
