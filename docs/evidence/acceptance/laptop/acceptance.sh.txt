#!/usr/bin/env bash
# Laptop acceptance from a fresh clone of the commit under test.
# usage: acceptance.sh SHA
set -uo pipefail
SHA=$1
REPO=/c/dev/tools/z-image-consumer
C=/c/dev/tools/zic-accept
A=$C/accept
ORACLE=$REPO/runs/oracle-laptop
PIXELS=1f2f553fe7cf69128a5dd052f19d19cbc65e2040adac5d201efe77f14222778a  # oracle hanfu-1024-s42 RGB
FAILED=0
step() { echo; echo "=== $(date -u +%H:%M:%S) $*"; }
check() { local status=$1; shift; if [ "$status" -eq 0 ]; then echo "PASS: $*"; else echo "FAIL ($status): $*"; FAILED=1; fi; }

rm -rf $C
git clone -q $REPO $C && git -C $C checkout -q $SHA
mkdir -p $A
cd $C
step "provenance"
{ echo "commit $(git rev-parse HEAD)"; echo "tree state:"; git status --porcelain --untracked-files=all; echo "(end)";
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader; } | tee $A/provenance.txt

step "uv sync"
uv sync > $A/uv-sync.log 2>&1; check $? "uv sync"
PY=$C/.venv/Scripts/python.exe
$PY -c "import torch,diffusers,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version(),'diffusers',diffusers.__version__,'transformers',transformers.__version__)" | tee -a $A/provenance.txt

step "check"
uv run python -m zimage_consumer check 2>&1 | tee $A/check.log; check ${PIPESTATUS[0]} "check"

step "download, interrupted after the first converted shard"
$PY tools/fetch_weights.py models/Z-Image-Turbo > $A/fetch-1.log 2>&1 &
FETCH=$!
until $PY -c "
import json,sys
try: r=json.load(open('models/Z-Image-Turbo/CONVERSION.json',encoding='utf-8'))
except Exception: sys.exit(1)
sys.exit(0 if any(k.startswith('transformer/') and v.get('done') for k,v in r['files'].items()) else 1)" 2>/dev/null; do
    if ! kill -0 $FETCH 2>/dev/null; then break; fi
    sleep 5
done
taskkill //F //T //PID $(cat /proc/$FETCH/winpid) > /dev/null 2>&1 || kill $FETCH
wait $FETCH 2>/dev/null
echo "interrupted; done so far:"
$PY -c "import json;r=json.load(open('models/Z-Image-Turbo/CONVERSION.json',encoding='utf-8'));print([k for k,v in r['files'].items() if v.get('done')])" | tee $A/fetch-interrupted.txt
ls -la models/ .fetch-staging 2>/dev/null | head -20 | tee -a $A/fetch-interrupted.txt
step "download resumed"
START=$(date +%s)
uv run python tools/fetch_weights.py models/Z-Image-Turbo > $A/fetch-2.log 2>&1; check $? "fetch resumed"
echo "resume took $(( $(date +%s) - START )) s"
$PY - <<'EOF' | tee $A/weights-compare.txt
import json, sys
sys.path.insert(0, ".")
from zimage_consumer import provenance
new = provenance.snapshot("models/Z-Image-Turbo")
old = provenance.snapshot("C:/dev/tools/z-image-consumer/models/Z-Image-Turbo")
print("new", new); print("old", old)
sys.exit(0 if new["files_sha256"] == old["files_sha256"] and new["revision"] == old["revision"] else 1)
EOF
check ${PIPESTATUS[0]} "converted weights equal to the existing snapshot's"
ls models/ | tee -a $A/weights-compare.txt
[ ! -e models/.fetch-staging ] && [ ! -e .fetch-staging ]; check $? "staging removed"

step "calibrate"
uv run python tools/calibrate.py models/Z-Image-Turbo profile.json > $A/calibrate.log 2>&1; check $? "calibrate"
cp profile.json $A/

step "CLI, cold, 1024 hanfu: command to first PNG"
PROMPT=$($PY -c "import json,sys;sys.path.insert(0,'tools');from capture import expand_corpus;print(next(i['prompt'] for i in expand_corpus(json.load(open('benchmarks/corpus.json',encoding='utf-8'))) if i['id']=='hanfu-1024-s42'))")
START=$(date +%s.%N)
uv run python -m zimage_consumer generate "$PROMPT" --size 1024x1024 --seed 42 --vram 5.8 --ram 9 --out $A/cli > $A/cli.log 2>&1
STATUS=$?
END=$(date +%s.%N)
check $STATUS "CLI generate"
echo "command to first PNG: $($PY -c "print(round($END - $START, 1))") s" | tee $A/cli-time.txt
grep -q "pixels ${PIXELS:0:16}" $A/cli.log; check $? "CLI pixels are the oracle's"
tail -2 $A/cli.log

step "capture hanfu-1024-s42, new process, against the oracle"
for run in cold warm; do
    uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus.json runs/acc-$run --runtime consumer \
        --vram-budget-gib 5.5 --ram-gib 9 --machine profile.json --vae-tiling exact \
        --prompt-cache-entries 16 --prompt-cache-dir $A/prompt-cache --items hanfu-1024-s42 > $A/capture-$run.log 2>&1
    check $? "capture $run"
    uv run python tools/compare_runs.py $ORACLE runs/acc-$run --expect hanfu-1024-s42 2>&1 | tee $A/compare-$run.txt
    check ${PIPESTATUS[0]} "hanfu-1024-s42 $run against the oracle"
    cp runs/acc-$run/hanfu-1024-s42/manifest.json $A/manifest-1024-$run.json
done
grep -o '"prompt_cache": "[a-z]*"' runs/acc-warm/hanfu-1024-s42/manifest.json | tee $A/warm-prompt-cache.txt

step "2048 exact at 5.8 / 9 GiB"
uv run python tools/capture.py models/Z-Image-Turbo benchmarks/corpus-highres.json runs/acc-2048 --runtime consumer \
    --vram-budget-gib 5.8 --ram-gib 9 --machine profile.json --vae-tiling exact --items hanfu-2048-s42 > $A/capture-2048.log 2>&1
check $? "capture 2048"
uv run python tools/compare_runs.py $REPO/runs/lbm2-v5.8-r9-2048 runs/acc-2048 --expect hanfu-2048-s42 2>&1 | tee $A/compare-2048.txt
check ${PIPESTATUS[0]} "2048 equal to the earlier laptop run of the consumer"
cp runs/acc-2048/hanfu-2048-s42/manifest.json $A/manifest-2048.json
uv run python tools/budget_report.py runs/acc-2048 | tee $A/report-2048.txt

step "insufficient budgets"
uv run python -m zimage_consumer generate "$PROMPT" --size 2048x2048 --vram 2.0 --ram 9 --out $A/refused > $A/refused-vram.log 2>&1
STATUS=$?; [ $STATUS -ne 0 ] && grep -q "does not fit" $A/refused-vram.log; check $? "VRAM 2.0 at 2048 refused (exit $STATUS)"
uv run python -m zimage_consumer generate "$PROMPT" --size 2048x2048 --vram 5.8 --ram 2 --out $A/refused > $A/refused-ram.log 2>&1
STATUS=$?; [ $STATUS -ne 0 ] && grep -q "does not fit" $A/refused-ram.log; check $? "RAM 2 at 2048 refused (exit $STATUS)"
[ ! -e $A/refused ] || [ -z "$(ls -A $A/refused)" ]; check $? "nothing written for refused requests"
cat $A/refused-vram.log $A/refused-ram.log

step "recovery after errors"
uv run python tools/recovery_check.py models/Z-Image-Turbo profile.json --expect-pixels $PIXELS --report $A/recovery.json > $A/recovery.log 2>&1
check $? "recovery"
tail -8 $A/recovery.log

step "shared GPU"
uv run python tools/shared_gpu_check.py models/Z-Image-Turbo profile.json --expect-pixels $PIXELS --report $A/shared-gpu.json > $A/shared-gpu.log 2>&1
check $? "shared GPU"
tail -8 $A/shared-gpu.log

step "CPU tests in the clone"
uv run python -m unittest discover -s tests > $A/unittest.log 2>&1; check $? "unit tests"
tail -3 $A/unittest.log

echo
[ $FAILED -eq 0 ] && echo "ACCEPTANCE PASSED" || echo "ACCEPTANCE FAILED"
echo done > $A/acceptance.done
