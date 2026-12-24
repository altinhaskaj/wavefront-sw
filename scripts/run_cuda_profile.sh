#!/bin/bash
# Nsight Compute reports: tiled vs optimized, T = 512, one middle launch.
set -e
mkdir -p logs
for name in tiled opt; do
  nvcc -O3 -std=c++17 -arch=sm_75 src/cuda/sw_cuda_$name.cu -o sw_cuda_$name
  ncu --kernel-name tile_kernel --launch-skip 180 --launch-count 1 --set full \
      ./sw_cuda_$name 100000 90000 2 512 > logs/ncu_${name}_T512.txt
done
grep -E "Static Shared|Dynamic Shared|Block Limit|Occupancy|No Eligible|SM Busy|Duration|DRAM Throughput|Waves Per SM|Grid Size|tile_kernel\(" \
     logs/ncu_tiled_T512.txt logs/ncu_opt_T512.txt
