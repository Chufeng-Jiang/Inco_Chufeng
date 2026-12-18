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
if [[ "$1" == profile-* ]]; then
    umask 077
    mkdir -p traces inference_responses tables
    export SGLANG_PROFILE_V2=0 SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS=0 SGLANG_PROFILE_RECORD_SHAPES=1
fi
stamp=$(date +%Y%m%d-%H%M%S-%N)
python -B -u scripts/experiment.py "$1" "$stamp" 2>&1 | tee "logs/$1-$stamp.log"
