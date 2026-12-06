#!/usr/bin/env bash
# Groups of images (docs/multi-image.md) under the planner, on the laptop emulation:
# the same eight items at 512x512 and eight at 1024x1024 run one at a time (group 1),
# in groups of 2 and in groups of 4, each configuration in its own process. Every image
# must be bitwise equal to the original's reference (tools/compare_runs.py: all
# recorded tensors, the pixels, the PNG), whatever group it ran in; the manifests
# carry the times (tools/group_report.py).
# usage: tools/group_matrix.sh MACHINE.json   (on Vast)
# Environment: VRAM, RAM (budgets, default 5.5 and 8 GiB), SIZES, GROUPS_, PREFIX (of the
# run directories and logs, default gm); NO_STEP_HASHES=1 records nothing during the denoise
# (production timing; the comparison then covers the other tensors, the pixels, the PNG).
# Any failed command or difference stops the script with a non-zero status;
# logs/$PREFIX-matrix.done is written only when everything passed.
set -euo pipefail
cd "$(dirname "$0")/.."
MACHINE=$1
PY=${PY:-.venv/bin/python}
CAPTURE="$PY tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json"
VRAM=${VRAM:-5.5}
RAM=${RAM:-8}
PREFIX=${PREFIX:-gm}
EXTRA=()
ALLOW=()
if [ -n "${NO_STEP_HASHES:-}" ]; then EXTRA=(--no-step-hashes); ALLOW=(--allow-missing 'step*' 'prompt_embeds*'); fi
ITEMS_512="cat-512-s42 hanfu-512-s42 neon_sign-512-s42 chinese_poster-512-s42 portrait-512-s42 landscape-512-s42 anime-512-s42 food-512-s42"
# Two groups of 4 that share prompts (hanfu with three seeds, cat and neon_sign with two)
ITEMS_1024="hanfu-1024-s42 hanfu-1024-s7 hanfu-1024-s1234 cat-1024-s42 cat-1024-s7 neon_sign-1024-s42 neon_sign-1024-s7 portrait-1024-s42"
rm -f logs/$PREFIX-matrix.done logs/$PREFIX-matrix.log

for size in ${SIZES:-512 1024}; do
    items=ITEMS_$size
    for group in ${GROUPS_:-1 2 4}; do
        run=runs/$PREFIX-$size-g$group
        rm -rf $run
        $CAPTURE $run --runtime consumer --vram-budget-gib $VRAM --ram-gib $RAM --machine $MACHINE \
            --vae-tiling exact --group $group "${EXTRA[@]}" --items ${!items} > logs/$PREFIX-$size-g$group.log 2>&1
        echo "== $size, group $group, VRAM $VRAM GiB, RAM $RAM GiB" >> logs/$PREFIX-matrix.log
        $PY tools/compare_runs.py runs/reference-group $run --expect ${!items} "${ALLOW[@]}" >> logs/$PREFIX-matrix.log 2>&1
    done
done
echo done > logs/$PREFIX-matrix.done
