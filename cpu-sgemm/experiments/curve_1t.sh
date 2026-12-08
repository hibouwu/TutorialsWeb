#!/usr/bin/env bash
# Tier 1 curve scan of the single-core steps v0-v4 (docs/EXPERIMENT_PLAN.md §5.1). The gaps are
# multiples, so median times and GFLOPS per size are enough (METHODOLOGY §5.1). PROCESSES
# independent processes, sizes in forward order in odd processes and reverse in even ones;
# inside a process the rounds design interleaves all selected candidates in one binary.
# Every version runs at its own locked parameters: v2 ("blocked_scalar") at SGEMM_V2_BS from
# search.sh v2, v2b ("blocked_autovec") at SGEMM_V2B_BS from search.sh v2b.
# Slow kernels are held to MAX_SECONDS per slot.
#   scripts/measure.sh ./experiments/curve_1t.sh
#   IMPLS=naive,ikj_scalar,blocked_scalar,blocked_autovec scripts/measure.sh ./experiments/curve_1t.sh
# Settings (environment): CORE (2), SIZES (64,128,256,511,512,513,1023,1024,1025,2048),
# PROCESSES (2), BLOCKS (4), MAX_SECONDS (10), IMPLS, ALLOW_DEFAULTS=1 (informal: source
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
    BLOCKS=${BLOCKS:-4}; MAX_SECONDS=${MAX_SECONDS:-10}
fi
IMPLS=${IMPLS:-naive,ikj_scalar,blocked_scalar,blocked_autovec,avx2_8x8,avx2_gotoblas_pack,openblas_avx2,openblas}
EXP_VARS=(CORE SIZES PROCESSES BLOCKS MAX_SECONDS IMPLS QUICK ALLOW_DEFAULTS)

# Map selected implementation names back to their parameter versions so partial runs
# (e.g., v0 -> v2b before v3/v4 are locked) only require their own versions to be locked:
# blocked_scalar -> v2, blocked_autovec -> v2b (experiments/lib.sh IMPL).
declare -A VER_OF=()
for v in "${!IMPL[@]}"; do VER_OF[${IMPL[$v]}]=$v; done
required=()
IFS=, read -ra impl_list <<< "$IMPLS"
for name in "${impl_list[@]}"; do
    [[ $name == openblas || $name == openblas_avx2 ]] && continue
    v=${VER_OF[$name]:-}
    [[ -n $v ]] || { echo "curve_1t: unknown implementation '$name'" >&2; exit 2; }
    required+=("$v")
done
if (( ${#required[@]} )); then
    mapfile -t required < <(printf '%s\n' "${required[@]}" | sort -u)
fi

exp_begin curve_1t curve_1t "$@"
(( ${#required[@]} )) && exp_require_locked "${required[@]}"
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

main_impls=()
for name in "${impl_list[@]}"; do
    [[ $name == openblas || $name == openblas_avx2 ]] || main_impls+=("$name")
done
main_csv=$(IFS=,; echo "${main_impls[*]}")
report_args=("$OUT/summary.csv" --order "$IMPLS" -o "$OUT/curve.md")
(( ${#main_impls[@]} >= 2 )) && [[ $main_csv != "$IMPLS" ]] && report_args+=(--main "$main_csv")

python3 scripts/curve_report.py "${report_args[@]}"
python3 scripts/plot.py "$OUT/summary.csv" -o "$OUT/curve.svg"
log "curve: $OUT/curve.md, $OUT/curve.svg"
