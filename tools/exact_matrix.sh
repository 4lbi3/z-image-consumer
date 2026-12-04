#!/usr/bin/env bash
# Exact mode under every budget, on Vast: the full corpus once, then a matrix of
# VRAM budgets x RAM caches x resolutions. Every run uses the exact VAE decode
# (--vae-tiling exact) and must be bitwise equal to the original's reference runs.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo"
NORMAL="cat-512-s42 hanfu-1024-s42 neon_sign-wide-s42"
HIGHRES="hanfu-1536-s42 hanfu-2048-s42"
ALLOW="--allow-missing text.hidden_states.*"

$CAPTURE benchmarks/corpus.json runs/ex-corpus --runtime consumer --ram-cache-gib 6 --prompt-cache-entries 16 \
    --vae-tiling exact > logs/ex-corpus.log 2>&1
$PY tools/compare_runs.py runs/reference-group runs/ex-corpus $ALLOW > logs/ex-corpus-compare.log 2>&1

for vram in ${VRAMS:-3.5 4.5 5.5}; do
    for cache in ${CACHES:-0 6}; do
        run=runs/ex-v$vram-c$cache
        $CAPTURE benchmarks/corpus.json $run --runtime consumer --vram-budget-gib $vram --ram-cache-gib $cache \
            --vae-tiling exact --items $NORMAL > logs/ex-v$vram-c$cache.log 2>&1
        $CAPTURE benchmarks/corpus-highres.json $run-hr --runtime consumer --vram-budget-gib $vram \
            --ram-cache-gib $cache --vae-tiling exact --items $HIGHRES >> logs/ex-v$vram-c$cache.log 2>&1
        {
            echo "== VRAM $vram GiB, cache $cache GiB"
            $PY tools/compare_runs.py runs/reference-group $run $ALLOW | tail -1
            $PY tools/compare_runs.py runs/reference-highres $run-hr $ALLOW | tail -1
        } >> logs/ex-matrix.log 2>&1
    done
done
echo done > logs/ex-matrix.done
