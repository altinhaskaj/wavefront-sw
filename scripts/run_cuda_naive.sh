#!/bin/bash
# Times the naive CUDA kernel: 5 runs per size, ID 2.
set -e
mkdir -p logs
LOG=logs/cuda_naive_$(date +%Y%m%d_%H%M%S).txt
FLAGS="-O3 -std=c++17 -arch=sm_75"
nvcc $FLAGS src/cuda/sw_cuda_naive.cu -o sw_cuda_naive
{
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvcc --version | tail -n 2
  echo "flags: $FLAGS"
  for size in "20000 20000" "50000 50000" "100000 90000"; do
    for run in 1 2 3 4 5; do
      echo "N M = $size run $run: $(./sw_cuda_naive $size 2)"
    done
  done
} | tee $LOG
