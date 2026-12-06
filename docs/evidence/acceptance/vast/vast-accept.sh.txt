#!/usr/bin/env bash
# VAST acceptance of one commit, from a clone made from a git bundle.
set -u
cd /workspace/zic-accept
A=accept
mkdir -p $A
LOCK=/workspace/LOCK.zimage-accept
release() { mv $LOCK /workspace/LOCK.released.zimage-accept.$(date -u +%Y%m%d%H%M); }
trap release EXIT
{ echo "commit $(git rev-parse HEAD)"; echo "tree state:"; git status --porcelain --untracked-files=no; echo "(end)";
  nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv,noheader;
  .venv/bin/python -c "import torch,diffusers,transformers;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version(),'diffusers',diffusers.__version__,'transformers',transformers.__version__)";
  .venv/bin/python -c "import sys,json;sys.path.insert(0,'.');from zimage_consumer import provenance;print(json.dumps({'code':provenance.code(),'model':provenance.snapshot('models/Z-Image-Turbo')}))"; } > $A/provenance.txt 2>&1
result() { echo "$(date -u +%H:%M:%S) $1: exit $2" | tee -a $A/results.txt; }
.venv/bin/python -m unittest discover -s tests > $A/unittest.log 2>&1; result "unit tests" $?
.venv/bin/python -m zimage_consumer check > $A/check.log 2>&1; result "check" $?
tools/exact_matrix.sh; result "exact_matrix" $?
tools/budget_matrix.sh logs/vast-calibrated5.json; result "budget_matrix" $?
tools/perf_matrix.sh logs/vast-calibrated5.json; result "perf_matrix" $?
tools/decode_matrix.sh > $A/decode-matrix.out 2>&1; result "decode_matrix" $?
ls logs/*.done >> $A/results.txt 2>&1
echo finished >> $A/results.txt
