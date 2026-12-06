#!/usr/bin/env bash
# Phase 1 pilot: repeatability and offload-mode independence on one item.
# usage: tools/phase1_pilot.sh   (from any directory: it works in its own checkout)
# Any failed command stops the script with a non-zero status; PILOT_DONE is printed only
# when every capture and comparison passed.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY=${PY:-.venv/bin/python}
[ -f tools/capture.py ] && [ -x "$PY" ] || { echo "no checkout with its environment in $ROOT ($PY)" >&2; exit 1; }
CAP="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
mkdir -p logs
rm -rf runs/pilot runs/pilot-group
mkdir -p runs/pilot
$CAP runs/pilot/groupA --runtime group --items hanfu-1024-s42 --save-tensors > logs/pilot-groupA.log 2>&1
$CAP runs/pilot/groupB --runtime group --items hanfu-1024-s42 > logs/pilot-groupB.log 2>&1
$CAP runs/pilot/hybrid --runtime hybrid --items hanfu-1024-s42 > logs/pilot-hybrid.log 2>&1
$CAP runs/pilot/sequential --runtime sequential --items hanfu-1024-s42 > logs/pilot-sequential.log 2>&1
$CAP runs/pilot/multi --runtime group --items cat-512-s42 hanfu-1024-s42 > logs/pilot-multi.log 2>&1
for other in groupB hybrid sequential multi; do
  echo "== groupA vs $other"
  $PY tools/compare.py runs/pilot/groupA/hanfu-1024-s42 runs/pilot/$other/hanfu-1024-s42 --quiet
done
echo PILOT_DONE
