#!/bin/bash
set -eu
P=${P:-python}
mkdir -p study/runlog
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
task=$1;shift
for name in "$@";do
 "$P" -u study/"$task".py "$name" >>study/runlog/"$task"_"$name".log 2>&1
done
