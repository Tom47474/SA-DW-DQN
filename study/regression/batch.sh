#!/bin/bash
set -eu
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "${LOGS:=logs}"
export LOGS
printf '%s\n' "$@" | xargs -P 4 -n 1 sh -c '"${P:-python}" -u run.py "$1" >"$LOGS/$1.log" 2>&1 || { tail -12 "$LOGS/$1.log";exit 1; }' job
