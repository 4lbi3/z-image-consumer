#!/usr/bin/env bash
# The planner in charge: the runtime gets a VRAM and a RAM budget and nothing else;
# budget.plan chooses the cache before every image. Each run must stay bitwise equal
# to the original's reference, keep its RAM under the budget, and take about the
# time the plan predicted (tools/budget_report.py).
# usage: tools/budget_matrix.sh MACHINE.json   (on Vast)
# CONFIGS="vram:ram[:refused,...] ...": the ids after the second colon are the ones the
# planner must refuse at that budget. Any failed command, missing item, unexpected
# refusal, difference, or peak RSS over the RAM budget (tools/budget_report.py, also with
# the right pixels) stops the script with a non-zero status; logs/bm-matrix.done is
# written only when everything passed.
set -euo pipefail
cd "$(dirname "$0")/.."
MACHINE=$1
PY=${PY:-.venv/bin/python}
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo"
NORMAL="cat-512-s42 hanfu-1024-s42 neon_sign-wide-s42"
HIGHRES="hanfu-1536-s42 hanfu-2048-s42"
rm -f logs/bm-matrix.done logs/bm-matrix.log

for config in ${CONFIGS:-5.5:4:hanfu-2048-s42 5.5:8 5.5:12 4.0:6:hanfu-2048-s42 3.5:10:hanfu-2048-s42 3.0:12}; do
    IFS=: read -r vram ram refused <<< "$config"
    refused=${refused//,/ }
    expected_hr=""
    for id in $HIGHRES; do
        [[ " $refused " == *" $id "* ]] || expected_hr="$expected_hr $id"
    done
    run=runs/bm-v$vram-r$ram
    rm -rf $run $run-hr
    $CAPTURE benchmarks/corpus.json $run --runtime consumer --vram-budget-gib $vram --ram-gib $ram \
        --machine $MACHINE --vae-tiling exact --items $NORMAL > logs/bm-v$vram-r$ram.log 2>&1
    $CAPTURE benchmarks/corpus-highres.json $run-hr --runtime consumer --vram-budget-gib $vram --ram-gib $ram \
        --machine $MACHINE --vae-tiling exact --items $HIGHRES >> logs/bm-v$vram-r$ram.log 2>&1
    echo "== VRAM $vram GiB, RAM $ram GiB" >> logs/bm-matrix.log
    $PY tools/budget_report.py $run $run-hr >> logs/bm-matrix.log 2>&1
    $PY tools/compare_runs.py runs/reference-group $run --expect $NORMAL >> logs/bm-matrix.log 2>&1
    $PY tools/compare_runs.py runs/reference-highres $run-hr --expect $expected_hr \
        ${refused:+--expect-refused $refused} >> logs/bm-matrix.log 2>&1
done
echo done > logs/bm-matrix.done
