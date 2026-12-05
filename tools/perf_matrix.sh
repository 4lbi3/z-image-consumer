#!/usr/bin/env bash
# Performance mode under the budgets of budget_matrix.sh: the planner chooses the
# weights (bf16 or FP8) and the decode (exact or tiled) before every image. For each
# budget: the time against the plan and against exact mode (tools/budget_report.py),
# RAM within the budget, and the quality against the original (tools/quality.py).
# Images whose profile is exact must still be identical ("identical" in quality.py).
# usage: tools/perf_matrix.sh MACHINE.json   (CONFIGS="vram:ram ...", PREFIX=pm)
set -u
cd "$(dirname "$0")/.."
MACHINE=$1
PY=${PY:-.venv/bin/python}
PREFIX=${PREFIX:-pm}
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo"
NORMAL=${NORMAL:-"cat-512-s42 hanfu-1024-s42 neon_sign-wide-s42"}
HIGHRES=${HIGHRES:-"hanfu-1536-s42 hanfu-2048-s42"}
REFERENCE=${REFERENCE:-runs/reference-group}
REFERENCE_HR=${REFERENCE_HR:-runs/reference-highres}

for config in ${CONFIGS:-5.5:4 5.5:8 5.5:12 4.0:6 3.5:10 3.0:12}; do
    vram=${config%%:*}; ram=${config##*:}
    run=runs/$PREFIX-v$vram-r$ram
    rm -rf $run $run-hr
    $CAPTURE benchmarks/corpus.json $run --runtime consumer --mode performance --vram-budget-gib $vram \
        --ram-gib $ram --machine $MACHINE --items $NORMAL > logs/$PREFIX-v$vram-r$ram.log 2>&1
    $CAPTURE benchmarks/corpus-highres.json $run-hr --runtime consumer --mode performance --vram-budget-gib $vram \
        --ram-gib $ram --machine $MACHINE --items $HIGHRES >> logs/$PREFIX-v$vram-r$ram.log 2>&1
    {
        echo "== VRAM $vram GiB, RAM $ram GiB"
        $PY tools/budget_report.py $run $run-hr
        $PY tools/quality.py $REFERENCE $run
        [ -d $run-hr ] && $PY tools/quality.py $REFERENCE_HR $run-hr
    } >> logs/$PREFIX-matrix.log 2>&1
done
echo done > logs/$PREFIX-matrix.done
