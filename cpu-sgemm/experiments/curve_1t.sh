#!/usr/bin/env bash
# Tier 1 curve scan of the single-core steps v0-v4 (docs/EXPERIMENT_PLAN.md §5.1). The gaps are
# multiples, so median times and GFLOPS per size are enough (METHODOLOGY §5.1). PROCESSES
# independent processes, sizes in forward order in odd processes and reverse in even ones;
# inside a process the rounds design interleaves the candidates. v2-v4 run with their locked
# parameters (search.sh first). Slow kernels are held to MAX_SECONDS per slot.
# Internal control (NOVEC=1): ikj with compiler auto-vectorization disabled, a separate build
# run in its own processes, so it is a contour, not a paired comparison.
#   scripts/measure.sh ./experiments/curve_1t.sh
# Settings (environment): CORE (2), SIZES (64,128,256,511,512,513,1023,1024,1025,2048),
# PROCESSES (2), BLOCKS (2), MAX_SECONDS (10), NOVEC (1), ALLOW_DEFAULTS=1 (informal: source
# defaults for versions not locked yet), QUICK=1: smoke test (2 small sizes, short slots).
# Output: results/<host>/curve_1t/<stamp>/ (curve.md, curve.svg, summary.csv, raw.csv, meta).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
CORE=${CORE:-2}
QUICK=${QUICK:-0}
if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-64,128}; PROCESSES=${PROCESSES:-2}; BLOCKS=${BLOCKS:-1}; MAX_SECONDS=${MAX_SECONDS:-0.2}
else
    SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}; PROCESSES=${PROCESSES:-2}
    BLOCKS=${BLOCKS:-2}; MAX_SECONDS=${MAX_SECONDS:-10}
fi
NOVEC=${NOVEC:-1}
IMPLS=naive,ikj,blocked,avx2_8x8,avx2_gotoblas_pack,openblas
EXP_VARS=(CORE SIZES PROCESSES BLOCKS MAX_SECONDS NOVEC IMPLS QUICK ALLOW_DEFAULTS)

exp_begin curve_1t curve_1t "$@"
exp_require_locked v2 v3 v4
exp_build
log "verify $IMPLS"
taskset -c "$CORE" build/verify --impl "$IMPLS" --threads 1 > "$OUT/verify.log"
reversed=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
order() { if (( $1 % 2 )); then echo "$SIZES"; else echo "$reversed"; fi; }

for ((p = 1; p <= PROCESSES; ++p)); do
    log "process $p/$PROCESSES: $IMPLS, sizes $(order "$p")"
    taskset -c "$CORE" build/bench --impl "$IMPLS" --design rounds --blocks "$BLOCKS" \
        --sizes "$(order "$p")" --threads 1 --max-seconds "$MAX_SECONDS" --session "curve_1t-p$p" \
        --raw "$OUT/raw.csv" --csv "$OUT/summary.csv" --meta "$OUT/meta-$p.json" \
        > "$OUT/bench-$p.txt"
done

csvs=("$OUT/summary.csv")
labels=naive,ikj,blocked,avx2_8x8,avx2_gotoblas_pack,openblas
if [[ $NOVEC == 1 ]]; then
    novec=build/novec-$$
    EXP_TMP+=("$novec")
    log "control: ikj without auto-vectorization (separate build $novec)"
    # -fno-tree-vectorize turns off both loop and SLP vectorization in GCC.
    if ! { cmake -S . -B "$novec" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-fno-tree-vectorize" &&
           cmake --build "$novec" -j --target bench verify; } > "$OUT/build-novec.log" 2>&1; then
        tail -20 "$OUT/build-novec.log"
        log "control build failed (full log: $OUT/build-novec.log)"
        exit 1
    fi
    echo "ikj_novec bench sha256: $(sha256sum "$novec/bench" | cut -d' ' -f1)" >> "$OUT/provenance.txt"
    taskset -c "$CORE" "$novec/verify" --impl ikj --threads 1 > "$OUT/verify-novec.log"
    for ((p = 1; p <= PROCESSES; ++p)); do
        log "control process $p/$PROCESSES"
        taskset -c "$CORE" "$novec/bench" --impl ikj:ikj_novec --design rounds --blocks "$BLOCKS" \
            --sizes "$(order "$p")" --threads 1 --max-seconds "$MAX_SECONDS" \
            --session "curve_1t-novec-p$p" --raw "$OUT/raw-novec.csv" \
            --csv "$OUT/summary-novec.csv" --meta "$OUT/meta-novec-$p.json" > "$OUT/bench-novec-$p.txt"
    done
    csvs+=("$OUT/summary-novec.csv")
    labels=naive,ikj_novec,ikj,blocked,avx2_8x8,avx2_gotoblas_pack,openblas
fi

python3 scripts/curve_report.py "${csvs[@]}" --order "$labels" -o "$OUT/curve.md"
python3 - "${csvs[@]}" "$OUT/curve-all.csv" <<'EOF'
import sys
lines = []
for i, path in enumerate(sys.argv[1:-1]):
    rows = open(path).read().splitlines()
    lines += rows if i == 0 else rows[1:]
open(sys.argv[-1], "w").write("\n".join(lines) + "\n")
EOF
python3 scripts/plot.py "$OUT/curve-all.csv" -o "$OUT/curve.svg"
log "curve: $OUT/curve.md, $OUT/curve.svg"
