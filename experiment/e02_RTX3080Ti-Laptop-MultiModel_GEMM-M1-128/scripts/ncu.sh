#!/usr/bin/env bash
set -euo pipefail
ncu=${NCU:-/opt/nvidia/nsight-compute/2025.1.1/ncu}
base=traces/boundary
mkdir -p raw tables
test ! -e "$base.ncu-rep"
"$ncu" --version
nvidia-smi
git -C ../../sglang rev-parse HEAD
metrics=sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,launch__grid_size,launch__block_size,gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__warps_active.avg.pct_of_peak_sustained_active,sm__cycles_active.avg.pct_of_peak_sustained_elapsed,dram__bytes_read.sum,dram__bytes_write.sum,sm__cycles_elapsed.avg.per_second
set -x
"$ncu" --profile-from-start off --graph-profiling node --clock-control none --cache-control all --metrics "$metrics" --export "$base" python -B scripts/experiment.py probe
"$ncu" --import "$base.ncu-rep" --page raw --csv --print-units base > raw/boundary.csv
