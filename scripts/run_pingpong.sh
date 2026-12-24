#!/usr/bin/env bash
# Part B.1: ping-pong benchmark between 2 ranks. Saves a log file.
cd "$(dirname "$0")/.." || exit 1
mkdir -p build logs
echo '*' > build/.gitignore

if [ -d /c/msys64/ucrt64/bin ]; then          # Windows: MSYS2 + MS-MPI
    PATH="/c/msys64/ucrt64/bin:$PATH"
    g++ -O3 -Wall -Wextra src/mpi/pingpong.cpp -o build/pingpong -lmsmpi || exit 1
else                                          # Linux
    mpicxx -O3 -DOMPI_SKIP_MPICXX src/mpi/pingpong.cpp -o build/pingpong || exit 1
fi

LOG=logs/pingpong_$(date +%Y%m%d_%H%M%S).log
{
    echo "# date: $(date)"
    echo "# system: $(uname -a)"
    echo "# placement: 2 ranks on one machine"
    echo "# compiler: $(g++ --version | head -n 1)"
    mpiexec -n 2 build/pingpong | tr -d '\r'
} | tee "$LOG"

echo "Saved to $LOG"