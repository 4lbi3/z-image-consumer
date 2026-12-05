#!/bin/bash
# Phase 1 pilot: repeatability and offload-mode independence on one item.
set -u
cd /workspace/z-image-consumer
PY=.venv/bin/python
CAP="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
rm -rf runs/pilot runs/pilot-group
mkdir -p runs/pilot
$CAP runs/pilot/groupA --runtime group --items hanfu-1024-s42 --save-tensors 2>&1 | grep -E "^hanfu|Error|error" 
$CAP runs/pilot/groupB --runtime group --items hanfu-1024-s42 2>&1 | grep -E "^hanfu|Error|error"
$CAP runs/pilot/hybrid --runtime hybrid --items hanfu-1024-s42 2>&1 | grep -E "^hanfu|Error|error"
$CAP runs/pilot/sequential --runtime sequential --items hanfu-1024-s42 2>&1 | grep -E "^hanfu|Error|error"
$CAP runs/pilot/multi --runtime group --items cat-512-s42 hanfu-1024-s42 2>&1 | grep -E "^hanfu|^cat|Error|error"
for other in groupB hybrid sequential multi/hanfu-1024-s42; do
  echo "== groupA vs $other"
  $PY tools/compare.py runs/pilot/groupA/hanfu-1024-s42 runs/pilot/$other$( [ "$other" = multi/hanfu-1024-s42 ] || echo /hanfu-1024-s42) --quiet
done
echo PILOT_DONE
