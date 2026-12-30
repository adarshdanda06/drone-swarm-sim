#!/bin/sh
cd "$(dirname "$0")/.."
sh scripts/m2_sweep.sh
sh scripts/m3_sweep.sh
echo ALLDONE
