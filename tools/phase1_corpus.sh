#!/bin/bash
# Phase 1: position-in-process check, then the whole corpus with the group-offload reference.
set -u
cd /workspace/z-image-consumer
PY=.venv/bin/python
CAP="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
rm -rf runs/pilot/multi
$CAP runs/pilot/multi --runtime group --items cat-512-s42 hanfu-1024-s42 2>&1 | grep -E "^hanfu|^cat|Error"
echo "== groupA vs hanfu as second item in one process"
$PY tools/compare.py runs/pilot/groupA/hanfu-1024-s42 runs/pilot/multi/hanfu-1024-s42 --quiet
$CAP runs/reference-group --runtime group 2>&1 | grep -E -- "-s[0-9]+: |Error|Traceback"
echo CORPUS_DONE
