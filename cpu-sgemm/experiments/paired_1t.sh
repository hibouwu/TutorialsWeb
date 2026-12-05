#!/usr/bin/env bash
# Tier 2 paired confirmation of the single-core steps v4-v9 (docs/EXPERIMENT_PLAN.md §5.2): each
# adjacent pair with both versions at their locked parameters, in one binary, ABBA/BAAB blocks
# in independent processes, two stages (paired_compare in experiments/lib.sh), on the holdout
# sizes that took no part in any search.
#   step 05 v4 vs v5 (k unroll)    06 v5 vs v6 (software prefetch)   07 v6 vs v7 (schedule fence)
#   step 08 v7 vs v8 (AVX-512)     09 v8 vs v9 (assembly)            ref v9 vs openblas
# Internal controls (CONTROLS=1), separate builds and so contours, not significance tests:
#   06: single-stream prefetch ablation of the locked v6 (off, A only, B only, A+B, A+B+C)
#   08: v7 and v8 forced to the same shape and blocking (YMM vs ZMM), paired in that one build
#   scripts/measure.sh ./experiments/paired_1t.sh               # all steps
#   STEPS=06 scripts/measure.sh ./experiments/paired_1t.sh      # one step (the §1.1 loop)
# Settings (environment): STEPS (05,06,07,08,09,ref), CORE (2), SIZES (384,511,513,768,1023,1025,
# 1536), CONFIDENCE (0.95), R0 (12; 16 at 0.99), MAX_SESSIONS (40), BLOCKS (2), BATCH (auto),
# THRESHOLD (0.01), PLAN_GAIN, DIAG (1), DIAG_REPS (100), CONTROLS (1), ALLOW_DEFAULTS=1
# (informal: source defaults for versions not locked yet), QUICK=1: smoke test.
# Output: results/<host>/paired_1t/<stamp>/step<NN>/ (ci.txt, ci.csv, plan.txt, raw.csv, meta,
# k1 diagnosis, controls) and overview.md.
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
declare -A STEP_BASE=([05]=v4 [06]=v5 [07]=v6 [08]=v7 [09]=v8 [ref]=v9)
declare -A STEP_NEW=([05]=v5 [06]=v6 [07]=v7 [08]=v8 [09]=v9 [ref]=openblas)
STEPS=${STEPS:-05,06,07,08,09,ref}
CORE=${CORE:-2}
CPUS=$CORE
THREADS=1
QUICK=${QUICK:-0}
CONFIDENCE=${CONFIDENCE:-0.95}
if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-384,511}; R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-6}; BLOCKS=${BLOCKS:-1}
    DIAG_REPS=${DIAG_REPS:-5}; BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
else
    SIZES=${SIZES:-384,511,513,768,1023,1025,1536}; BLOCKS=${BLOCKS:-2}; DIAG_REPS=${DIAG_REPS:-100}
    if [[ $CONFIDENCE == 0.99 ]]; then R0=${R0:-16}; else R0=${R0:-12}; fi
    MAX_SESSIONS=${MAX_SESSIONS:-40}; BENCH_EXTRA=${BENCH_EXTRA:-}
fi
BATCH=${BATCH:-auto}
THRESHOLD=${THRESHOLD:-0.01}
PLAN_GAIN=${PLAN_GAIN:-}
DIAG=${DIAG:-1}
CONTROLS=${CONTROLS:-1}
if (( MAX_SESSIONS < R0 )); then echo "paired_1t: MAX_SESSIONS=$MAX_SESSIONS < R0=$R0" >&2; exit 2; fi
IFS=, read -ra steps <<< "$STEPS"
versions=()
for st in "${steps[@]}"; do
    [[ -n ${STEP_BASE[$st]:-} ]] || { echo "paired_1t: unknown step '$st' (05..09, ref)" >&2; exit 2; }
    versions+=("${STEP_BASE[$st]}")
    [[ ${STEP_NEW[$st]} == openblas ]] || versions+=("${STEP_NEW[$st]}")
done
impl_of() { if [[ $1 == openblas ]]; then echo openblas; else echo "${IMPL[$1]}"; fi; }
EXP_VARS=(STEPS CORE SIZES CONFIDENCE R0 MAX_SESSIONS BLOCKS BATCH THRESHOLD PLAN_GAIN DIAG
          DIAG_REPS CONTROLS BENCH_EXTRA QUICK ALLOW_DEFAULTS)

exp_begin paired_1t paired_1t "$@"
exp_require_locked $(printf '%s\n' "${versions[@]}" | sort -u)
exp_build
impls=$(for v in "${versions[@]}" openblas; do impl_of "$v"; done | sort -u | paste -sd, -)
log "verify $impls"
taskset -c "$CORE" build/verify --impl "$impls" --threads 1 > "$OUT/verify.log"

control_build() {  # control_build DIR FLAGS: a verified extra build for an internal control
    local dir=$1 flags=$2
    EXP_TMP+=("$dir")
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-controls.log" 2>&1; then
        log "control build failed: $flags (see $OUT/build-controls.log)"
        exit 1
    fi
    echo "control build $dir ($flags): bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" \
        >> "$OUT/provenance.txt"
}

prefetch_ablation() {  # step 06: each prefetch stream of the locked v6 alone (contour)
    local d=$OUT/step06/ablation tag set a b pa pb
    mkdir -p "$d"
    # A and B streams at the locked distances, or the source defaults where the lock turned them off.
    a=$(python3 scripts/tuned_flags.py v6 --get pfa); (( a )) || a=2
    pa=$(python3 scripts/tuned_flags.py v6 --get pka); (( pa )) || pa=1
    b=$(python3 scripts/tuned_flags.py v6 --get pfb); (( b )) || b=2
    pb=$(python3 scripts/tuned_flags.py v6 --get pkb); (( pb )) || pb=1
    local -a configs=(
        "off:pfa=0,pka=0,pfb=0,pkb=0,pfc=0"
        "a_only:pfa=$a,pka=$pa,pfb=0,pkb=0,pfc=0"
        "b_only:pfa=0,pka=0,pfb=$b,pkb=$pb,pfc=0"
        "ab:pfa=$a,pka=$pa,pfb=$b,pkb=$pb,pfc=0"
        "abc:pfa=$a,pka=$pa,pfb=$b,pkb=$pb,pfc=1"
    )
    for entry in "${configs[@]}"; do
        tag=${entry%%:*} set=${entry#*:}
        log "step06 ablation: $tag ($set)"
        control_build "build/ablation-$tag-$$" "$(python3 scripts/tuned_flags.py v6 --set "$set")"
        taskset -c "$CORE" "build/ablation-$tag-$$/verify" --impl avx2_prefetch --threads 1 \
            >> "$d/verify.log"
        # shellcheck disable=SC2086
        taskset -c "$CORE" "build/ablation-$tag-$$/bench" --impl "avx2_prefetch:$tag" \
            --sizes "$SIZES" --threads 1 ${BENCH_EXTRA:-} --session "${OUT##*/}-ablation-$tag" \
            --csv "$d/summary.csv" --meta "$d/meta-$tag.json" > "$d/bench-$tag.txt"
        rm -rf "build/ablation-$tag-$$"
    done
    python3 scripts/curve_report.py "$d/summary.csv" --order off,a_only,b_only,ab,abc -o "$d/ablation.md" \
        > /dev/null
    log "step06 ablation: $d/ablation.md"
}

same_shape_isa() {  # step 08: v7 and v8 at one common shape and blocking, paired in one build
    local nr mr mc set dir=build/isa-$$
    nr=$(python3 scripts/tuned_flags.py v7 --get nr)
    mr=$(python3 scripts/tuned_flags.py v7 --get mr)
    mc=$(python3 scripts/tuned_flags.py v7 --get mc)
    if (( nr != 16 )); then  # v8 has no 8-wide tile: use 6x16 with v7's blocking
        mr=6 nr=16 mc=$(( mc / 6 * 6 > 6 ? mc / 6 * 6 : 6 ))
    fi
    set=mr=$mr,nr=$nr,mc=$mc
    log "step08 control: v7 and v8 both at $(python3 scripts/tuned_flags.py v7 --set "$set" | tr ' ' '\n' | grep -E '_(MR|NR|MC|NC|KC)=' | paste -sd' ')"
    control_build "$dir" "$(python3 scripts/tuned_flags.py v7 --set "$set") $(python3 scripts/tuned_flags.py v7 --as v8 --set "$set")"
    taskset -c "$CORE" "$dir/verify" --impl avx2_params_tuned,avx512_params_tuned --threads 1 \
        >> "$OUT/verify.log"
    # Two processes (forward and reverse size order) without the blind plan: a contour.
    local save_r0=$R0 save_batch=$BATCH save_diag=$DIAG
    R0=2 BATCH=auto DIAG=0 PLAN=0 BENCH=$dir/bench
    paired_compare step08/same-shape avx2_params_tuned avx512_params_tuned
    R0=$save_r0 BATCH=$save_batch DIAG=$save_diag
    unset PLAN BENCH
    rm -rf "$dir"
}

for st in "${steps[@]}"; do
    base=$(impl_of "${STEP_BASE[$st]}") new=$(impl_of "${STEP_NEW[$st]}")
    paired_compare "step$st" "$base" "$new"
    if [[ $CONTROLS == 1 && $st == 06 ]]; then prefetch_ablation; fi
    if [[ $CONTROLS == 1 && $st == 08 ]]; then same_shape_isa; fi
done

python3 - "$OUT" "${steps[@]}" <<'EOF' | tee "$OUT/overview.md"
import csv, os, sys
out, steps = sys.argv[1], sys.argv[2:]
print("| 步骤 | 对比 | N | 进程数 | 增益 | 区间 | 判定 |")
print("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
for st in steps:
    p = os.path.join(out, f"step{st}", "ci.csv")
    if not os.path.exists(p):
        print(f"| {st} | — | — | — | — | — | 无结果 |")
        continue
    capped = " （未补齐）" if os.path.exists(os.path.join(out, f"step{st}", "CAPPED")) else ""
    for r in csv.DictReader(open(p, newline="")):
        print(f"| {st} | {r['base']} → {r['new']} | {r['N']} | {r['processes']} | "
              f"{100 * float(r['gain']):+.2f}% | [{100 * float(r['gain_lo']):+.2f}%, "
              f"{100 * float(r['gain_hi']):+.2f}%] | {r['verdict']}{capped} |")
EOF
