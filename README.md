# Wavefronts at Scale: Parallel Smith-Waterman

CE-403 Advances in Parallel Programming, International Balkan University.
Author: Altin Haskaj. Student ID 1006592, so the parameter k = 2.

Every program prints:

    best=<score> i=<row> j=<col> checksum=<value> time=<seconds>

Time covers the computation only, not sequence generation.

## Folders

| Folder | Contents |
|---|---|
| `include/` | Shared generator and scoring parameters |
| `src/seq/` | Sequential two-row version |
| `src/openmp/` | Anti-diagonal and tiled OpenMP versions |
| `src/mpi/` | Ping-pong benchmark and pipelined MPI version |
| `src/cuda/` | Naive, tiled and optimized CUDA kernels |
| `src/hybrid/` | MPI + OpenMP hybrid (extension D2) |
| `scripts/` | Experiment scripts |
| `logs/` | Raw measurement logs |

## Hardware and tools

- CPU runs: Intel i7-13620H (10 cores, 16 threads), Windows,
  MSYS2 UCRT64 g++ 16.2.0, MS-MPI 10.1.
- GPU runs: Tesla T4 on Google Colab, CUDA 13.0.

## Build (Windows, MSYS2)

    mkdir build
    g++ -O3 -fopenmp src/seq/sw_seq.cpp -o build/sw_seq
    g++ -O3 -fopenmp src/openmp/sw_omp_diag.cpp -o build/sw_diag
    g++ -O3 -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled
    g++ -O3 src/mpi/sw_mpi.cpp -o build/sw_mpi -lmsmpi
    g++ -O3 -fopenmp src/hybrid/sw_hybrid.cpp -o build/sw_hybrid -lmsmpi

## Build (CUDA)

    nvcc -O3 -std=c++17 -arch=sm_75 src/cuda/sw_cuda_opt.cu -o sw_cuda_opt

## Run

Arguments: N and M are the sequence lengths, ID is the parameter number,
T is the tile size, BH is the MPI block height.

    build/sw_seq N M ID
    build/sw_diag N M ID
    build/sw_tiled N M ID T
    mpiexec -n P build/sw_mpi N M ID BH
    mpiexec -n P -env OMP_NUM_THREADS t build/sw_hybrid N M ID BH T
    ./sw_cuda_naive N M ID
    ./sw_cuda_tiled N M ID T
    ./sw_cuda_opt N M ID T

## Public tests (ID 0)

| N x M | best | i | j | checksum |
|---|---|---|---|---|
| 10 x 10 | 4 | 3 | 5 | 53 |
| 1000 x 1000 | 22 | 356 | 813 | 1026557 |
| 2000 x 3000 | 24 | 1994 | 2135 | 6187447 |
| 20000 x 20000 | 32 | 4969 | 18131 | 411094352 |

## Experiments

Run from the project folder, for example `bash scripts/run_openmp.sh`.
CUDA scripts need an NVIDIA GPU.

| Script | Measures | Log used for results |
|---|---|---|
| `run_openmp.sh` | OpenMP speedup and tile size | `openmp_20261224_002905*` |
| `run_pingpong.sh` | Latency and bandwidth | `pingpong_*` |
| `run_blockheight.sh` | MPI block height, model vs measured | `blockheight_20261224_014214*` |
| `run_scaling.sh` | MPI strong and weak scaling | `scaling_20261224_033406*` |
| `run_cuda_naive.sh` | Naive kernel | `cuda_naive_20261224_160244.txt` |
| `run_cuda_tiled.sh` | Tiled kernel, tile size | `cuda_tiled_20261224_171459.txt` |
| `run_cuda_opt.sh` | Optimized kernel, tile size | `cuda_opt_20261224_172709.txt` |
| `run_cuda_profile.sh` | Nsight Compute profiles | `ncu_*_T512.txt` |
| `run_hybrid.sh` | Hybrid vs pure MPI | `hybrid_20261224_184715*` |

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

## Makefile

    make          # builds all CPU versions into build/
    make cuda     # builds the three CUDA kernels (needs nvcc)

On Windows with MSYS2 the command is `mingw32-make`. Install it with
`pacman -S mingw-w64-ucrt-x86_64-make`.