#!/usr/bin/env bash
# Runs every experiment. CPU parts need MPI, CUDA parts need an NVIDIA GPU.
# Usage: bash scripts/run_all.sh
# Takes a long time and heats a laptop.
set -e
cd "$(dirname "$0")/.."

for s in run_openmp run_openmp_large run_pingpong run_blockheight run_scaling run_hybrid; do
    echo "===== $s ====="
    bash "scripts/$s.sh"
done

if command -v powershell.exe > /dev/null; then
    echo "===== peak_memory ====="
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/peak_memory.ps1
else
    echo "PowerShell not found: peak memory measurement skipped (Windows only)."
fi

if command -v nvcc > /dev/null; then
    for s in run_cuda_naive run_cuda_tiled run_cuda_opt run_cuda_profile; do
        echo "===== $s ====="
        bash "scripts/$s.sh"
    done
else
    echo "nvcc not found: CUDA experiments skipped (run them on a GPU machine)."
fi
echo "All experiments finished. Logs are in logs/."