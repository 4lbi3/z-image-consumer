#!/usr/bin/env bash
# The planned exact decode (decode.py) against the original, decoder only: the latents
# saved by capture.py (--save-only vae.decode_input) decoded under many VRAM limits;
# every output must have the reference's SHA-256. Also the source of the decode
# time model (tools/decode_fit.py).
# usage: tools/decode_matrix.sh   (on Vast, after the latents runs below exist)
set -u
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-logs/decode-matrix.jsonl}
CHECK="$PY tools/decode_check.py models/Z-Image-Turbo"
NORMAL="--latents runs/dec-latents --reference runs/reference-group"
HIGHRES="--latents runs/dec-latents-hr runs/dec-latents-hr2 --reference runs/reference-highres"
rm -f $OUT
$CHECK $NORMAL --method reference --json $OUT
$CHECK $HIGHRES --method reference --json $OUT
$CHECK $NORMAL --method planned --limit-gib 2 1 0.6 0.3 --json $OUT
$CHECK $HIGHRES --method planned --limit-gib 6 5 4.5 4 3 2.5 2 1.5 1 --json $OUT \
    --items hanfu-1536-s42 landscape-1536-s42 chinese_poster-1536-s42 interior-1536-s42
$CHECK $HIGHRES --method planned --limit-gib 6 5 4.5 4 3 2 1.5 --json $OUT \
    --items hanfu-2048-s42 landscape-2048-s42 chinese_poster-2048-s42 interior-2048-s42
echo done
