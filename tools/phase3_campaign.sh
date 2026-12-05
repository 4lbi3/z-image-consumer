#!/usr/bin/env bash
# Phase 3 campaign on Vast: the full corpus with the proposed profile, then a RAM
# cache sweep on a mixed workload of eight different prompts. Each run is a new
# process. Laptop limits are emulated: 5.5 GiB device VRAM budget, O_DIRECT reads,
# RSS gate.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
MIXED="cat-1024-s42 portrait-1024-s42 landscape-1024-s42 food-1024-s42 anime-512-s42 interior-512-s42 macro-512-s42 product-512-s42"

$CAPTURE runs/p3-corpus --runtime consumer --ram-cache-gib 6 --prompt-cache-entries 16 --max-rss-gib 9 \
    > logs/p3-corpus.log 2>&1
$PY tools/compare_runs.py runs/reference-group runs/p3-corpus --allow-missing 'text.hidden_states.*' \
    > logs/p3-corpus-compare.log 2>&1
$PY tools/summarize.py runs/p3-corpus >> logs/p3-corpus-compare.log 2>&1

for cache in 0 3 6; do
    $CAPTURE runs/p3-mixed-c$cache --runtime consumer --ram-cache-gib $cache --prompt-cache-entries 16 \
        --items $MIXED > logs/p3-mixed-c$cache.log 2>&1
done
$CAPTURE runs/p3-mixed-c6-ditfirst --runtime consumer --ram-cache-gib 6 --cache-policy dit-first \
    --prompt-cache-entries 16 --items $MIXED > logs/p3-mixed-c6-ditfirst.log 2>&1
for run in runs/p3-mixed-*; do
    $PY tools/compare_runs.py runs/reference-group "$run" --allow-missing 'text.hidden_states.*' | tail -1
done > logs/p3-mixed-compare.log 2>&1
echo done > logs/p3-campaign.done
