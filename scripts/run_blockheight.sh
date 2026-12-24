#!/usr/bin/env bash
# Part B.4: measure T(Bh) and compare it with the performance model.
# Usage: bash scripts/run_blockheight.sh [N] [M] [ID] [P]
cd "$(dirname "$0")/.." || exit 1
mkdir -p build logs
echo '*' > build/.gitignore

N=${1:-100000}
M=${2:-90000}
ID=${3:-2}
P=${4:-4}
RUNS=${RUNS:-5}
PAUSE=${PAUSE:-20}     # seconds of cooling before every run
HEIGHTS=${HEIGHTS:-"16 32 64 128 256 512 1024 2048 4096"}

if [ -d /c/msys64/ucrt64/bin ]; then          # Windows: MSYS2 + MS-MPI
    PATH="/c/msys64/ucrt64/bin:$PATH"
    g++ -O3 -Wall -Wextra -fopenmp src/seq/sw_seq.cpp -o build/sw_seq || exit 1
    g++ -O3 -Wall -Wextra src/mpi/sw_mpi.cpp -o build/sw_mpi -lmsmpi || exit 1
    PIN="-affinity -affinity_layout seq:P"    # one physical core per rank
else                                          # Linux + Open MPI
    g++ -O3 -Wall -Wextra -fopenmp src/seq/sw_seq.cpp -o build/sw_seq || exit 1
    mpicxx -O3 -DOMPI_SKIP_MPICXX src/mpi/sw_mpi.cpp -o build/sw_mpi || exit 1
    PIN="--bind-to core"
fi

# alpha and beta come from the newest ping-pong log.
PP=$(ls logs/pingpong_*.log 2>/dev/null | tail -n 1)
ALPHA=$(sed -n 's/.*alpha_us=\([0-9.]*\).*/\1/p' "$PP")
BETA=$(sed -n 's/.*beta_ns_per_byte=\([0-9.]*\).*/\1/p' "$PP")
[ -n "$ALPHA" ] && [ -n "$BETA" ] || { echo "No ping-pong log found"; exit 1; }

STAMP=$(date +%Y%m%d_%H%M%S)
RAW=logs/blockheight_${STAMP}_raw.log
CSV=logs/blockheight_${STAMP}_summary.csv
{
    echo "date: $(date)"
    echo "system: $(uname -a)"
    echo "compiler: $(g++ --version | head -n 1)"
    echo "N=$N M=$M ID=$ID P=$P runs=$RUNS pause=$PAUSE pin=$PIN"
    echo "alpha_us=$ALPHA beta_ns_per_byte=$BETA from $PP"
} > "$RAW"

EXPECTED=""
# run_once LABEL COMMAND... : cools down, runs once, sets T, stops on wrong result
run_once() {
    local label=$1; shift
    local line result
    sleep "$PAUSE"
    line=$("$@" | tr -d '\r')
    echo "$label $line" >> "$RAW"
    result=${line%% time=*}
    [ -n "$result" ] || { echo "No output from: $*"; exit 1; }
    [ -z "$EXPECTED" ] && EXPECTED=$result
    [ "$result" = "$EXPECTED" ] || { echo "WRONG RESULT: $result (expected $EXPECTED)"; exit 1; }
    T=${line##*time=}
}
# pick K times... : prints the K-th smallest time
pick() { local k=$1; shift; printf '%s\n' "$@" | sort -g | sed -n "${k}p"; }
MID=$(( (RUNS + 1) / 2 ))

# tc = time for one cell, from the pinned sequential run.
SEQ_TIMES=""
for r in $(seq "$RUNS"); do
    run_once "seq run=$r" mpiexec $PIN -n 1 build/sw_seq "$N" "$M" "$ID"
    SEQ_TIMES="$SEQ_TIMES $T"
done
TSEQ=$(pick $MID $SEQ_TIMES)
TC=$(awk -v t="$TSEQ" -v n="$N" -v m="$M" 'BEGIN {printf "%.6f", t / (n * m) * 1e9}')

BEST_BH=$(awk -v n="$N" -v m="$M" -v p="$P" -v tc="$TC" -v a="$ALPHA" -v b="$BETA" 'BEGIN {
    tc *= 1e-9; a *= 1e-6; b *= 1e-9
    if (p > 1) printf "%.1f", sqrt(n * (a + 4*b) / ((p - 1) * (m * tc / p + 4*b)))
    else print "none" }')

echo "T_seq=$TSEQ s  tc=$TC ns  predicted_best_Bh=$BEST_BH" | tee -a "$RAW"

# One round measures every height once. The order flips each round.
REVERSED=$(printf '%s\n' $HEIGHTS | tac | tr '\n' ' ')
declare -A TIMES
for r in $(seq "$RUNS"); do
    if (( r % 2 )); then ORDER=$HEIGHTS; else ORDER=$REVERSED; fi
    echo "round $r of $RUNS..."
    for BH in $ORDER; do
        run_once "bh=$BH run=$r" mpiexec $PIN -n "$P" build/sw_mpi "$N" "$M" "$ID" "$BH"
        TIMES[$BH]+=" $T"
    done
done

echo "bh,measured_s,predicted_s,speedup,min_s,max_s" | tee "$CSV"
for BH in $HEIGHTS; do
    awk -v h="$BH" -v t="$(pick $MID ${TIMES[$BH]})" -v lo="$(pick 1 ${TIMES[$BH]})" \
        -v hi="$(pick $RUNS ${TIMES[$BH]})" -v s="$TSEQ" -v n="$N" -v m="$M" -v p="$P" \
        -v tc="$TC" -v a="$ALPHA" -v b="$BETA" 'BEGIN {
        tc *= 1e-9; a *= 1e-6; b *= 1e-9
        model = (n/h + p - 1) * (h*(m/p)*tc + a + 4*b*(h+1))
        printf "%d,%.6f,%.6f,%.2f,%.6f,%.6f\n", h, t, model, s/t, lo, hi }' | tee -a "$CSV"
done
echo "Done. Raw log: $RAW   Summary: $CSV"