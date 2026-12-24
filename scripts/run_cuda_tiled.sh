#!/bin/bash
# Tile size study for the tiled CUDA kernel: 5 runs per size, ID 2.
set -e
mkdir -p logs
LOG=logs/cuda_tiled_$(date +%Y%m%d_%H%M%S).txt
FLAGS="-O3 -std=c++17 -arch=sm_75"
nvcc $FLAGS src/cuda/sw_cuda_tiled.cu -o sw_cuda_tiled
{
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  nvcc --version | tail -n 2
  echo "flags: $FLAGS"
  for T in 64 128 256 512 1024 2048; do
    for run in 1 2 3 4 5; do
      echo "N M = 100000 90000 T = $T run $run: $(./sw_cuda_tiled 100000 90000 2 $T)"
    done
  done
} | tee $LOG
