#!/usr/bin/env bash
# Exact mode under every budget, on Vast: the full corpus once, then a matrix of
# VRAM budgets x RAM caches x resolutions. Every run uses the exact VAE decode
# (--vae-tiling exact) and must be bitwise equal to the original's reference runs.
# Any failed command, missing item or difference stops the script with a non-zero
# status, and logs/ex-matrix.done is written only when everything passed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo"
NORMAL="cat-512-s42 hanfu-1024-s42 neon_sign-wide-s42"
HIGHRES="hanfu-1536-s42 hanfu-2048-s42"
# The old marker goes first: if anything below fails, none is left to be taken for this run's.
rm -f logs/ex-matrix.done logs/ex-matrix.log
CORPUS_IDS=$($PY -c "import json,sys; sys.path.insert(0,'tools'); from capture import expand_corpus; \
print(' '.join(i['id'] for i in expand_corpus(json.load(open('benchmarks/corpus.json',encoding='utf-8')))))")

rm -rf runs/ex-corpus
$CAPTURE benchmarks/corpus.json runs/ex-corpus --runtime consumer --ram-cache-gib 6 --prompt-cache-entries 16 \
    --vae-tiling exact > logs/ex-corpus.log 2>&1
$PY tools/compare_runs.py runs/reference-group runs/ex-corpus --expect $CORPUS_IDS > logs/ex-corpus-compare.log 2>&1

for vram in ${VRAMS:-3.5 4.5 5.5}; do
    for cache in ${CACHES:-0 6}; do
        run=runs/ex-v$vram-c$cache
        rm -rf $run $run-hr
        $CAPTURE benchmarks/corpus.json $run --runtime consumer --vram-budget-gib $vram --ram-cache-gib $cache \
            --vae-tiling exact --items $NORMAL > logs/ex-v$vram-c$cache.log 2>&1
        $CAPTURE benchmarks/corpus-highres.json $run-hr --runtime consumer --vram-budget-gib $vram \
            --ram-cache-gib $cache --vae-tiling exact --items $HIGHRES >> logs/ex-v$vram-c$cache.log 2>&1
        echo "== VRAM $vram GiB, cache $cache GiB" >> logs/ex-matrix.log
        $PY tools/compare_runs.py runs/reference-group $run --expect $NORMAL >> logs/ex-matrix.log 2>&1
        $PY tools/compare_runs.py runs/reference-highres $run-hr --expect $HIGHRES >> logs/ex-matrix.log 2>&1
    done
done
echo done > logs/ex-matrix.done
