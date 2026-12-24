#!/usr/bin/env bash
# Part D2: MPI + OpenMP hybrid against pure MPI on the same number of cores.
# Usage: bash scripts/run_hybrid.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p build logs
echo '*' > build/.gitignore

ID=${ID:-2}
SN=${SN:-100000}; SM=${SM:-90000}
RUNS=${RUNS:-5}
PAUSE=${PAUSE:-15}              # seconds of cooling before every run
MPI_BH=${MPI_BH:-64}            # block height of pure MPI (from step 8)

if [ -d /c/msys64/ucrt64/bin ]; then          # Windows: MSYS2 + MS-MPI
    PATH="/c/msys64/ucrt64/bin:$PATH"
    g++ -O3 -Wall -Wextra -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1
    g++ -O3 -Wall -Wextra src/mpi/sw_mpi.cpp -o build/sw_mpi -lmsmpi || exit 1
    g++ -O3 -Wall -Wextra -fopenmp src/hybrid/sw_hybrid.cpp -o build/sw_hybrid -lmsmpi || exit 1
    launch() { local r=$1 t=$2; shift 2; mpiexec -n "$r" -env OMP_NUM_THREADS "$t" "$@"; }
else                                          # Linux + Open MPI
    g++ -O3 -Wall -Wextra -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1
    mpicxx -O3 -DOMPI_SKIP_MPICXX src/mpi/sw_mpi.cpp -o build/sw_mpi || exit 1
    mpicxx -O3 -fopenmp -DOMPI_SKIP_MPICXX src/hybrid/sw_hybrid.cpp -o build/sw_hybrid || exit 1
    launch() { local r=$1 t=$2; shift 2
        OMP_NUM_THREADS=$t mpiexec --oversubscribe --bind-to none -x OMP_NUM_THREADS -n "$r" "$@"; }
fi

STAMP=$(date +%Y%m%d_%H%M%S)
RAW=logs/hybrid_${STAMP}_raw.log
CSV=logs/hybrid_${STAMP}_summary.csv
REF=$(build/sw_tiled "$SN" "$SM" "$ID" 1024 | tr -d '\r'); REF=${REF%% time=*}
{
    echo "date: $(date)"
    echo "system: $(uname -a)"
    echo "compiler: $(g++ --version | head -n 1)"
    echo "ID=$ID size=${SN}x${SM} runs=$RUNS pause=$PAUSE pinning=none"
    echo "reference: $REF"
} > "$RAW"

# run_once LABEL RANKS THREADS COMMAND... : sets T, stops on a wrong result
run_once() {
    local label=$1 r=$2 t=$3 line; shift 3
    sleep "$PAUSE"
    line=$(launch "$r" "$t" "$@" | tr -d '\r')
    echo "$label $line" >> "$RAW"
    [ "${line%% time=*}" = "$REF" ] || { echo "WRONG RESULT in $label: $line"; exit 1; }
    T=${line##*time=}
}
median() { printf '%s\n' "$@" | sort -g | sed -n "$(( ($# + 1) / 2 ))p"; }

echo "part 1: choosing BH and tile size (2 ranks x 4 threads)"
declare -A TUNE
KEYS="2048:256 4096:256 8192:256 2048:512 4096:512 8192:512"
for r in $(seq "$RUNS"); do
    echo "  round $r of $RUNS"
    if (( r % 2 )); then ORDER=$KEYS; else ORDER=$(printf '%s\n' $KEYS | tac); fi
    for k in $ORDER; do
        run_once "tune BH=${k%:*} T=${k#*:} run=$r" 2 4 \
            build/sw_hybrid "$SN" "$SM" "$ID" "${k%:*}" "${k#*:}"
        TUNE[$k]+=" $T"
    done
done
BEST=""; BEST_TIME=999999
for k in $KEYS; do
    m=$(median ${TUNE[$k]})
    echo "tune BH=${k%:*} T=${k#*:} median=$m" | tee -a "$RAW"
    if awk -v a="$m" -v b="$BEST_TIME" 'BEGIN { exit !(a < b) }'; then BEST=$k; BEST_TIME=$m; fi
done
BH=${BEST%:*}; TS=${BEST#*:}
echo "chosen: BH=$BH T=$TS" | tee -a "$RAW"

echo "part 2: hybrid against pure MPI"
CONFIGS="8:1 4:2 2:4 1:8 16:1 2:8"          # ranks:threads
declare -A RES
for r in $(seq "$RUNS"); do
    echo "  round $r of $RUNS"
    if (( r % 2 )); then ORDER=$CONFIGS; else ORDER=$(printf '%s\n' $CONFIGS | tac); fi
    for c in $ORDER; do
        R=${c%:*}; TH=${c#*:}
        if (( TH == 1 )); then
            run_once "mpi ranks=$R run=$r" "$R" 1 build/sw_mpi "$SN" "$SM" "$ID" "$MPI_BH"
        else
            run_once "hybrid ranks=$R threads=$TH run=$r" "$R" "$TH" \
                build/sw_hybrid "$SN" "$SM" "$ID" "$BH" "$TS"
        fi
        RES[$c]+=" $T"
    done
done

echo "version,ranks,threads,workers,median_s,min_s,max_s,gcups" | tee "$CSV"
for c in $CONFIGS; do
    R=${c%:*}; TH=${c#*:}
    if (( TH == 1 )); then V=mpi; else V=hybrid; fi
    lo=$(printf '%s\n' ${RES[$c]} | sort -g | head -n 1)
    hi=$(printf '%s\n' ${RES[$c]} | sort -g | tail -n 1)
    awk -v v=$V -v r=$R -v t=$TH -v m="$(median ${RES[$c]})" -v lo="$lo" -v hi="$hi" \
        -v n="$SN" -v mm="$SM" 'BEGIN {
        printf "%s,%d,%d,%d,%.6f,%.6f,%.6f,%.3f\n", v, r, t, r*t, m, lo, hi, n*mm/m/1e9 }' | tee -a "$CSV"
done
echo "Done. Raw log: $RAW   Summary: $CSV"