#!/bin/sh
cd /home/user/dev/drone-swarm
sh scripts/m3_sweep.sh
sh scripts/m4_sweep.sh
echo ALLDONE
