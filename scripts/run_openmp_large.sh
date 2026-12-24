#!/usr/bin/env bash
# Part A at the graded size: sequential and tiled OpenMP, with cooling pauses.
# Usage: bash scripts/run_openmp_large.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p build logs
[ -d /c/msys64/ucrt64/bin ] && PATH="/c/msys64/ucrt64/bin:$PATH"
g++ -O3 -Wall -Wextra -fopenmp src/seq/sw_seq.cpp -o build/sw_seq || exit 1
g++ -O3 -Wall -Wextra -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1

N=${N:-100000}; M=${M:-90000}; ID=${ID:-2}
RUNS=${RUNS:-5}; PAUSE=${PAUSE:-30}
STAMP=$(date +%Y%m%d_%H%M%S)
RAW=logs/openmp_large_${STAMP}_raw.log
CSV=logs/openmp_large_${STAMP}_summary.csv
{
    echo "date: $(date)"
    echo "system: $(uname -a)"
    echo "compiler: $(g++ --version | head -n 1)"
    echo "N=$N M=$M ID=$ID runs=$RUNS pause=$PAUSE tile=1024"
} > "$RAW"

REF=""
declare -A RES
CONFIGS="0 1 2 4 8 16"                  # 0 = sequential, else thread count
for r in $(seq "$RUNS"); do
    if (( r % 2 )); then ORDER=$CONFIGS; else ORDER=$(printf '%s\n' $CONFIGS | tac); fi
    for t in $ORDER; do
        sleep "$PAUSE"
        if (( t == 0 )); then
            line=$(build/sw_seq "$N" "$M" "$ID" | tr -d '\r')
        else
            line=$(OMP_NUM_THREADS=$t build/sw_tiled "$N" "$M" "$ID" 1024 | tr -d '\r')
        fi
        echo "threads=$t run=$r $line" | tee -a "$RAW"
        [ -z "$REF" ] && REF=${line%% time=*}
        [ "${line%% time=*}" = "$REF" ] || { echo "WRONG RESULT"; exit 1; }
        RES[$t]+=" ${line##*time=}"
    done
done

median() { printf '%s\n' "$@" | sort -g | sed -n "$(( ($# + 1) / 2 ))p"; }
BASE=$(median ${RES[0]})
echo "version,threads,median_s,speedup,gcups" | tee "$CSV"
for t in $CONFIGS; do
    awk -v t="$t" -v m="$(median ${RES[$t]})" -v b="$BASE" -v n="$N" -v mm="$M" 'BEGIN {
        printf "%s,%d,%.6f,%.2f,%.3f\n", t ? "tiled" : "seq", t ? t : 1, m, b / m, n * mm / m / 1e9 }' | tee -a "$CSV"
done
echo "Done. Raw log: $RAW"