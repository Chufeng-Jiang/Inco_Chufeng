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
mkdir -p raw tables figures reports traces
if [[ "$1" == scan || "$1" == counters ]]; then
  nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,clocks.mem,clocks_event_reasons.sw_thermal_slowdown --format=csv,nounits -lms 200 > "raw/$1-gpu-$(date +%s).csv" &
  monitor=$!
  trap 'kill "$monitor" || true' EXIT
fi
python -B -u scripts/experiment.py "$1" 2>&1 | tee "logs/$1-$(date +%Y%m%d-%H%M%S-%N).log"
