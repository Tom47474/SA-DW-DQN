#!/bin/bash
# Rebuild only in a disposable checkout. Training writes archive/ in place.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export P="${P:-python}"
"$P" inputs.py
"$P" design.py
bash run_sa.sh
for model in MR.Q BTR ROBB PQN MINTO-DQN MeDQN RLChain; do
  "$P" agents.py "$model"
done
for model in AdaChain IQL XQL AllDDQN AllMINTO AllZero; do
  "$P" matched.py "$model"
done
"$P" evaluate_control.py
"$P" diagnostics.py
"$P" ablate3.py
"$P" audit.py --legacy
