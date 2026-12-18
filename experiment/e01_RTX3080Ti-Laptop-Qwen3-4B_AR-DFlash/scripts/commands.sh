#!/usr/bin/env bash
set -euo pipefail
root=$(realpath ../..)
if [[ -f "$root/.venv/bin/activate" ]]; then source "$root/.venv/bin/activate"; fi
unset PYTHONPATH GEMM_CONTROL GAP_MODE
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0} MAX_JOBS=${MAX_JOBS:-3}
for cuda in "${CUDA_HOME:-}" "$root"/.venv/lib/python*/site-packages/nvidia/cu{13,12} /usr/local/cuda; do
  if [[ -n "$cuda" && -d "$cuda/bin" ]]; then
    export CUDA_HOME="$cuda" PATH="$cuda/bin:$PATH"
    export LD_LIBRARY_PATH="$cuda/lib:$cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$root/env/lib:/usr/lib/wsl/lib:$cuda/lib:$cuda/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
    break
  fi
done
mkdir -p logs metadata
stamp=$(date +%Y%m%d-%H%M%S-%N)
python -u scripts/experiment.py "$1" "$stamp" 2>&1 | tee "logs/$1-$stamp.log"
