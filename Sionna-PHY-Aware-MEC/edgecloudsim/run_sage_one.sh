#!/bin/sh
T=$1; P=$2; I=$3
EXTRA="-Dsionna.tableSuffix=_$T" ./job.sh SIONNA_NAJAH_FR1 $P $I 1200 2000 400 $T
