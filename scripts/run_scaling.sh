#!/usr/bin/env bash
# Part B.5: strong and weak scaling of the MPI pipeline.
# Usage: bash scripts/run_scaling.sh
cd "$(dirname "$0")/.." || exit 1
mkdir -p build logs
echo '*' > build/.gitignore

ID=${ID:-2}
BH=${BH:-64}                         # block height (flat optimum from step 8)
RANKS=${RANKS:-"1 2 4 6 8 10 16"}
RUNS=${RUNS:-5}
PAUSE=${PAUSE:-20}                   # seconds of cooling before every run
SN=${SN:-100000}; SM=${SM:-90000}    # strong scaling: fixed size
WN=${WN:-50000};  WM=${WM:-40000}    # weak scaling: N fixed, M = WM * P

if [ -d /c/msys64/ucrt64/bin ]; then          # Windows: MSYS2 + MS-MPI
    PATH="/c/msys64/ucrt64/bin:$PATH"
    g++ -O3 -Wall -Wextra -fopenmp src/seq/sw_seq.cpp -o build/sw_seq || exit 1
    g++ -O3 -Wall -Wextra -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1
    g++ -O3 -Wall -Wextra src/mpi/sw_mpi.cpp -o build/sw_mpi -lmsmpi || exit 1
    CORES=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Processor).NumberOfCores" | tr -d '\r')
    pin() {   # one rank per physical core, or per logical core if there are more ranks
        if (( $1 <= CORES )); then echo "-affinity -affinity_layout seq:P"
        else echo "-affinity -affinity_layout seq:L"; fi
    }
else                                          # Linux + Open MPI
    g++ -O3 -Wall -Wextra -fopenmp src/seq/sw_seq.cpp -o build/sw_seq || exit 1
    g++ -O3 -Wall -Wextra -fopenmp src/openmp/sw_omp_tiled.cpp -o build/sw_tiled || exit 1
    mpicxx -O3 -DOMPI_SKIP_MPICXX src/mpi/sw_mpi.cpp -o build/sw_mpi || exit 1
    CORES=$(lscpu -p=Core,Socket | grep -v '^#' | sort -u | wc -l)
    pin() {
        if (( $1 <= CORES )); then echo "--bind-to core"
        else echo "--oversubscribe --bind-to none"; fi
    }
fi

STAMP=$(date +%Y%m%d_%H%M%S)
RAW=logs/scaling_${STAMP}_raw.log
CSV=logs/scaling_${STAMP}_summary.csv
{
    echo "date: $(date)"
    echo "system: $(uname -a)"
    echo "compiler: $(g++ --version | head -n 1)"
    echo "physical cores: $CORES"
    echo "ID=$ID BH=$BH runs=$RUNS pause=$PAUSE strong=${SN}x${SM} weak=${WN}x(${WM}*P)"
} > "$RAW"

# run_once LABEL EXPECTED COMMAND... : cools down, runs once, sets T and RESULT
run_once() {
    local label=$1 expected=$2; shift 2
    local line
    sleep "$PAUSE"
    line=$("$@" | tr -d '\r')
    echo "$label $line" >> "$RAW"
    RESULT=${line%% time=*}
    [ -n "$RESULT" ] || { echo "No output from: $*"; exit 1; }
    if [ -n "$expected" ] && [ "$RESULT" != "$expected" ]; then
        echo "WRONG RESULT in $label: $RESULT (expected $expected)"; exit 1
    fi
    T=${line##*time=}
}
pick() { local k=$1; shift; printf '%s\n' "$@" | sort -g | sed -n "${k}p"; }
MID=$(( (RUNS + 1) / 2 ))
REVERSED=$(printf '%s\n' $RANKS | tac | tr '\n' ' ')

echo "sequential baseline..."
SEQ_TIMES=""; STRONG_REF=""
for r in $(seq "$RUNS"); do
    run_once "seq run=$r" "$STRONG_REF" mpiexec $(pin 1) -n 1 build/sw_seq "$SN" "$SM" "$ID"
    STRONG_REF=$RESULT
    SEQ_TIMES="$SEQ_TIMES $T"
done
TSEQ=$(pick $MID $SEQ_TIMES)
echo "T_seq=$TSEQ s" | tee -a "$RAW"

# Reference answer for every weak-scaling size, computed by the OpenMP version.
declare -A WREF
for P in $RANKS; do
    line=$(build/sw_tiled "$WN" $((WM * P)) "$ID" 1024 | tr -d '\r')
    WREF[$P]=${line%% time=*}
    echo "reference weak P=$P $line" >> "$RAW"
done

declare -A STRONG WEAK
for r in $(seq "$RUNS"); do
    if (( r % 2 )); then ORDER=$RANKS; else ORDER=$REVERSED; fi
    echo "round $r of $RUNS..."
    for P in $ORDER; do
        run_once "strong P=$P run=$r" "$STRONG_REF" \
            mpiexec $(pin $P) -n $P build/sw_mpi "$SN" "$SM" "$ID" "$BH"
        STRONG[$P]+=" $T"
        run_once "weak P=$P run=$r" "${WREF[$P]}" \
            mpiexec $(pin $P) -n $P build/sw_mpi "$WN" $((WM * P)) "$ID" "$BH"
        WEAK[$P]+=" $T"
    done
done

echo "type,ranks,N,M,median_s,min_s,max_s,speedup,efficiency,gcups" | tee "$CSV"
row() {   # TYPE P N M TIMES...
    local type=$1 p=$2 n=$3 m=$4; shift 4
    awk -v type="$type" -v p="$p" -v n="$n" -v m="$m" -v t="$(pick $MID "$@")" \
        -v lo="$(pick 1 "$@")" -v hi="$(pick $RUNS "$@")" -v base="$BASE" 'BEGIN {
        if (type == "strong") { s = base / t; e = s / p }        # speedup / ranks
        else                  { e = base / t; s = e * p }        # T(1) / T(P)
        printf "%s,%d,%d,%d,%.6f,%.6f,%.6f,%.2f,%.2f,%.3f\n",
               type, p, n, m, t, lo, hi, s, e, n * m / t / 1e9 }' | tee -a "$CSV"
}
BASE=$TSEQ
for P in $RANKS; do row strong $P $SN $SM ${STRONG[$P]}; done
BASE=$(pick $MID ${WEAK[1]})        # weak scaling is measured against 1 rank
for P in $RANKS; do row weak $P $WN $((WM * P)) ${WEAK[$P]}; done
echo "Done. Raw log: $RAW   Summary: $CSV"