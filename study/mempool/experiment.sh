#!/usr/bin/env bash
# Run from the project root. Baseline runs already archived are reused.
set -eu
export P="${P:-python}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OUT="${OUT:-$(mktemp -d)}"
echo "$OUT"
mkdir -p "$OUT/validation" "$OUT/logs"
cp study/cfad/validation/{Reserve,BTCUSDT}_* "$OUT/validation/"
"$P" -u study/cfad/train.py Mempool --folder "$OUT/validation" >"$OUT/logs/cfad.log" 2>&1 &
cfad=$!
printf '%s\n' TimesNet FreqMoE WPMixer xPatch TimeKAN TimeMixer PatchTST NS-Transformer DLinear |
  xargs -P 3 -n 1 sh -c '"$P" -u study/ts.py "$1" Mempool >"$OUT/logs/$1.log" 2>&1 || { tail -12 "$OUT/logs/$1.log"; exit 1; }' job
wait "$cfad"
"$P" study/cfad/select_model.py --root "$OUT"
"$P" study/cfad/evaluate.py --root "$OUT"
"$P" study/cfad/audit.py --root "$OUT"
"$P" study/mempool/replay.py --output "$OUT"
