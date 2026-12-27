#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PY="${P:-python}"
"$PY" ../inputs.py
"$PY" pilot.py
"$PY" select_policy.py
"$PY" aligned.py SA-DW-DQN compare
"$PY" aligned.py AllDDQN AllMINTO AllZero NoScene NoForecast NoDiff EqualWeight eta02 eta08 eta12
"$PY" report.py
"$PY" diagnostics_refine.py
"$PY" checks.py --median
"$PY" export_tables.py
"$PY" ../../fabric/plan.py
