#!/usr/bin/env bash
set -Eeuo pipefail
[[ ${GITHUB_ACTIONS:-} == true && $RUNNER_OS == Linux && $RUNNER_ARCH == X64 ]]
out="$RUNNER_TEMP/evidence"
mkdir -p "$out"
src="$GITHUB_WORKSPACE/study/fabric"
stage=build
finish() {
 rc=$?
 set +e
 cd "$RUNNER_TEMP/bench" || return
 if [[ -f nodes.pid ]]; then while read -r pid; do kill "$pid" 2>/dev/null; done <nodes.pid; fi
 if ((rc)); then
  for f in osn?.log peer.log service.log; do
    if [[ -s "$f" ]]; then tail -n 15 "$f" | cut -c1-500; fi
  done
 fi
 printf '%s\n' "$stage ($rc)" >"$out/stage.txt"
}
trap finish EXIT
bash "$src/ci/prepare.sh"
stage=channel
source "$src/ci/start.sh"
stage=probe
python "$src/ci/smoke.py"
stage=passed
