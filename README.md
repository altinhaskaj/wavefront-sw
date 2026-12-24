
## Run everything

    bash scripts/run_all.sh

CUDA experiments are skipped if `nvcc` is not found.

## Peak memory (Windows)

    powershell -ExecutionPolicy Bypass -File scripts\peak_memory.ps1

Log: `logs/memory_20261224_191344.txt`. The times in this log are not
benchmarks.

## Plots

    python3 plots/make_plots.py

Needs Python with matplotlib. It reads the logs and writes the plots and
`plots/summary.csv`.