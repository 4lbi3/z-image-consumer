#!/usr/bin/env bash
# Phase 3 campaign on Vast: the full corpus with the proposed profile, then a RAM
# cache sweep on a mixed workload of eight different prompts. Each run is a new
# process. Laptop limits are emulated: 5.5 GiB device VRAM budget, O_DIRECT reads,
# RSS gate. Any failed command, missing item or difference stops the script with a
# non-zero status; logs/p3-campaign.done is written only when everything passed.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=${PY:-.venv/bin/python}
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
MIXED="cat-1024-s42 portrait-1024-s42 landscape-1024-s42 food-1024-s42 anime-512-s42 interior-512-s42 macro-512-s42 product-512-s42"
mkdir -p logs
# The old marker goes first: if anything below fails, none is left to be taken for this run's.
rm -f logs/p3-campaign.done logs/p3-mixed-compare.log
CORPUS_IDS=$($PY -c "import json,sys; sys.path.insert(0,'tools'); from capture import expand_corpus; \
print(' '.join(i['id'] for i in expand_corpus(json.load(open('benchmarks/corpus.json',encoding='utf-8')))))")

rm -rf runs/p3-corpus
$CAPTURE runs/p3-corpus --runtime consumer --ram-cache-gib 6 --prompt-cache-entries 16 --max-rss-gib 9 \
    > logs/p3-corpus.log 2>&1
$PY tools/compare_runs.py runs/reference-group runs/p3-corpus --expect $CORPUS_IDS > logs/p3-corpus-compare.log 2>&1
$PY tools/summarize.py runs/p3-corpus >> logs/p3-corpus-compare.log 2>&1

for cache in 0 3 6; do
    rm -rf runs/p3-mixed-c$cache
    $CAPTURE runs/p3-mixed-c$cache --runtime consumer --ram-cache-gib $cache --prompt-cache-entries 16 \
        --max-rss-gib 9 --items $MIXED > logs/p3-mixed-c$cache.log 2>&1
done
rm -rf runs/p3-mixed-c6-ditfirst
$CAPTURE runs/p3-mixed-c6-ditfirst --runtime consumer --ram-cache-gib 6 --cache-policy dit-first \
    --prompt-cache-entries 16 --max-rss-gib 9 --items $MIXED > logs/p3-mixed-c6-ditfirst.log 2>&1
for run in runs/p3-mixed-c0 runs/p3-mixed-c3 runs/p3-mixed-c6 runs/p3-mixed-c6-ditfirst; do
    $PY tools/compare_runs.py runs/reference-group $run --expect $MIXED >> logs/p3-mixed-compare.log 2>&1
done
echo done > logs/p3-campaign.done
