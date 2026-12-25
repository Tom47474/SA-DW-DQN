#!/bin/bash
set -eu
cd "$(dirname "$0")"
export P="${P:-python}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export EXTERNAL="${EXTERNAL:-0}"
export RESULTS="${RESULTS:-$(mktemp -d)}"
export LOGS="$RESULTS/logs"
echo "$RESULTS"
bash batch.sh GRANDE RealMLP TabM TabR ModernNCA CG-CLR LearningChain MLP-PLR xRFM
if [ "$EXTERNAL" = 1 ]; then
  for d in BPD3 BPD4; do "$P" cooperative.py "$d"; done
  "$P" external.py
else
  for d in HFBTP BPD1 BPD2; do "$P" cooperative.py "$d"; done
fi
"$P" report.py
