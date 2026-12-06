#!/usr/bin/env bash
# Phase 1: position-in-process check, then the whole corpus with the group-offload reference.
# usage: tools/phase1_corpus.sh   (after phase1_pilot.sh; from any directory: it works in
# its own checkout). Any failed command stops the script with a non-zero status;
# CORPUS_DONE is printed only when everything passed.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PY=${PY:-.venv/bin/python}
[ -f tools/capture.py ] && [ -x "$PY" ] || { echo "no checkout with its environment in $ROOT ($PY)" >&2; exit 1; }
CAP="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
mkdir -p logs
rm -rf runs/pilot/multi
$CAP runs/pilot/multi --runtime group --items cat-512-s42 hanfu-1024-s42 > logs/pilot-multi.log 2>&1
echo "== groupA vs hanfu as second item in one process"
$PY tools/compare.py runs/pilot/groupA/hanfu-1024-s42 runs/pilot/multi/hanfu-1024-s42 --quiet
$CAP runs/reference-group --runtime group > logs/reference-group.log 2>&1
echo CORPUS_DONE
