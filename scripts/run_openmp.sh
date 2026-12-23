#!/usr/bin/env bash
# Part A measurements: median of RUNS runs for each configuration.
# Usage: bash scripts/run_openmp.sh [N] [M] [ID]
cd "$(dirname "$0")/.." || exit 1
if [ -d /c/msys64/ucrt64/bin ]; then PATH="/c/msys64/ucrt64/bin:$PATH"; fi

N=${1:-40000}
M=${2:-40000}
ID=${3:-2}
RUNS=${RUNS:-5}
THREADS=${THREADS:-"1 2 4 8 16"}
TILES=${TILES:-"64 128 256 512 1024 2048"}
BEST_T=${BEST_T:-1024}     # tile size for the thread-scaling test
FLAGS="-O3 -Wall -Wextra -fopenmp"

mkdir -p build logs
echo '*' > build/.gitignore          # never commit compiled programs

g++ $FLAGS src/seq/sw_seq.cpp          -o build/sw_seq   || exit 1
g++ $FLAGS src/openmp/sw_omp_diag.cpp  -o build/sw_diag  || exit 1
g++ $FLAGS src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1

STAMP=$(date +%Y%m%d_%H%M%S)
RAW=logs/openmp_${STAMP}_raw.log
CSV=logs/openmp_${STAMP}_summary.csv

{
    echo "date: $(date)"
    echo "system: $(uname -a)"
    echo "logical processors: $(nproc)"
    command -v powershell.exe >/dev/null && powershell.exe -NoProfile -Command \
        "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory" | tr -d '\r'
    g++ --version | head -n 1
    echo "flags: $FLAGS"
    echo "N=$N M=$M ID=$ID runs=$RUNS best_tile=$BEST_T"
} > "$RAW"

echo "version,threads,tile,median_seconds,speedup,gcups" > "$CSV"
EXPECTED=""
SEQ=""

# measure VERSION THREADS TILE COMMAND...
measure() {
    local version=$1 threads=$2 tile=$3
    shift 3
    local times="" line result
    for r in $(seq "$RUNS"); do
        line=$(OMP_NUM_THREADS=$threads "$@" | tr -d '\r')
        echo "$version threads=$threads tile=$tile run=$r $line" >> "$RAW"
        result=${line%% time=*}
        [ -z "$EXPECTED" ] && EXPECTED=$result
        if [ "$result" != "$EXPECTED" ]; then
            echo "WRONG RESULT in $version: $result (expected $EXPECTED)" | tee -a "$RAW"
            exit 1
        fi
        times="$times ${line##*time=}"
    done
    local median
    median=$(printf '%s\n' $times | sort -g | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')
    [ -z "$SEQ" ] && SEQ=$median
    awk -v v="$version" -v t="$threads" -v T="$tile" -v m="$median" \
        -v s="$SEQ" -v n="$N" -v k="$M" \
        'BEGIN {printf "%s,%s,%s,%.6f,%.2f,%.3f\n", v, t, T, m, s/m, n*k/m/1e9}' \
        | tee -a "$CSV"
}

measure seq 1 - build/sw_seq "$N" "$M" "$ID"
for t in $THREADS; do measure diag  "$t" -         build/sw_diag  "$N" "$M" "$ID"; done
for t in $THREADS; do measure tiled "$t" "$BEST_T" build/sw_tiled "$N" "$M" "$ID" "$BEST_T"; done
for T in $TILES;   do measure tiles 16  "$T"       build/sw_tiled "$N" "$M" "$ID" "$T"; done

echo "Done. Raw log: $RAW   Summary: $CSV"