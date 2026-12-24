#!/usr/bin/env bash
# Runs every experiment. CPU parts need MPI, CUDA parts need an NVIDIA GPU.
# Usage: bash scripts/run_all.sh
set -e
cd "$(dirname "$0")/.."

for s in run_openmp run_pingpong run_blockheight run_scaling run_hybrid; do
    echo "===== $s ====="
    bash "scripts/$s.sh"
done

if command -v nvcc > /dev/null; then
    for s in run_cuda_naive run_cuda_tiled run_cuda_opt run_cuda_profile; do
        echo "===== $s ====="
        bash "scripts/$s.sh"
    done
else
    echo "nvcc not found: CUDA experiments skipped (run them on a GPU machine)."
fi
echo "All experiments finished. Logs are in logs/."