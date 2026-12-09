#!/usr/bin/env bash
# Tier 2 paired confirmation of the single-core steps v4-v9 (docs/EXPERIMENT_PLAN.md §5.2): each
# adjacent pair with both versions at their locked parameters, in one binary, ABBA/BAAB blocks
# in independent processes, two stages (paired_compare in experiments/lib.sh), on the holdout
# sizes that took no part in any search.
#   step 05 v4 vs v5 (k unroll)    06 v5 vs v6 (software prefetch)   07 v6 vs v7 (8x8 -> tuned+fence)
#   ref_avx2 v7 vs openblas_avx2   08 v7 vs v8 (AVX-512)             09 v8 vs v9 (assembly)
#   ref v9 vs openblas (AVX-512)   ref_zen v9 vs openblas_avx2 (Zen)
# Internal controls (CONTROLS=1), separate builds and so contours, not significance tests:
#   05: v4 forced to v5's locked blocking (1x vs 4x k-unroll at identical blocking), paired with v5
#       in one control build; skipped when locked v4 and v5 already share identical blocking
#   06: prefetch ablation of the locked v6 by matrix group: off, A group (pfa+pka), B group
#       (pfb+pkb), both groups, both + C (groups of switches, not single streams)
#   07: v7 at its locked shape/blocking with schedule fence=0 vs fence=1 (when nr == 16)
#   08: v7 and v8 forced to the same shape and blocking (YMM vs ZMM), paired in that one control
#       build; v7 keeps its schedule fence (fence=1 if it had to move to 6x16), v8 has fence=0
#   09: v8 forced to v9's 12x32 blocking and prefetch (intrinsics vs assembly), paired with v9
#       in one control build; both share the same fence (v8's if locked at 12x32, else 1) so
#       edge tiles match; skipped only when both locked v8 and v9 already match that target
# Every control binary must report the expected `params` before it is timed (control_params).
#   scripts/measure.sh ./experiments/paired_1t.sh               # all steps
#   STEPS=06 scripts/measure.sh ./experiments/paired_1t.sh      # one step (the §1.1 loop)
# Settings (environment): STEPS (05,06,07,08,09,ref), CORE (2), SIZES (384,511,513,768,1023,1025,
# 1536), CONFIDENCE (0.95), R0 (12; 16 at 0.99), MAX_SESSIONS (40), BLOCKS (2), BATCH (auto),
# THRESHOLD (0.01), PLAN_GAIN, COMPARISONS (Bonferroni M, passed to both the blind plan and
# the final intervals; empty: tier2_ci.py's default 1), DIAG (1), DIAG_REPS (100), CONTROLS (1),
# ALLOW_DEFAULTS=1
# (informal: source defaults for versions not locked yet), QUICK=1: smoke test.
# Output: results/<host>/paired_1t/<stamp>/step<NN>/ (ci.txt, ci.csv, plan.txt, raw.csv, meta,
# k1 diagnosis, controls) and overview.md.
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
declare -A STEP_BASE=([05]=v4 [06]=v5 [07]=v6 [ref_avx2]=v7 [08]=v7 [09]=v8 [ref]=v9 [ref_zen]=v9)
declare -A STEP_NEW=([05]=v5 [06]=v6 [07]=v7 [ref_avx2]=openblas_avx2 [08]=v8 [09]=v9 [ref]=openblas [ref_zen]=openblas_avx2)
STEPS=${STEPS:-05,06,07,ref_avx2,08,09,ref,ref_zen}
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
COMPARISONS=${COMPARISONS:-}
DIAG=${DIAG:-1}
CONTROLS=${CONTROLS:-1}
if (( MAX_SESSIONS < R0 )); then echo "paired_1t: MAX_SESSIONS=$MAX_SESSIONS < R0=$R0" >&2; exit 2; fi
IFS=, read -ra steps <<< "$STEPS"
versions=()
for st in "${steps[@]}"; do
    [[ -n ${STEP_BASE[$st]:-} ]] || { echo "paired_1t: unknown step '$st' (05..09, ref_avx2, ref, ref_zen)" >&2; exit 2; }
    versions+=("${STEP_BASE[$st]}")
    [[ ${STEP_NEW[$st]} == openblas || ${STEP_NEW[$st]} == openblas_avx2 ]] || versions+=("${STEP_NEW[$st]}")
done
impl_of() {
    if [[ $1 == openblas || $1 == openblas_avx2 ]]; then echo "$1"; else echo "${IMPL[$1]}"; fi
}
EXP_VARS=(STEPS CORE SIZES CONFIDENCE R0 MAX_SESSIONS BLOCKS BATCH THRESHOLD PLAN_GAIN COMPARISONS DIAG
          DIAG_REPS CONTROLS BENCH_EXTRA QUICK ALLOW_DEFAULTS)

exp_begin paired_1t paired_1t "$@"
exp_require_locked $(printf '%s\n' "${versions[@]}" | sort -u)
exp_build
all_targets=("${versions[@]}")
for st in "${steps[@]}"; do all_targets+=("${STEP_NEW[$st]}"); done
impls=$(for v in "${all_targets[@]}"; do impl_of "$v"; done | sort -u | paste -sd, -)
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

control_params() {  # control_params DIR IMPL EXPECTED: the control build must report EXPECTED
    local dir=$1 impl=$2 want=$3 csv=$1/params-check-$2.csv got
    # One file per implementation: bench --csv appends, so a shared file would still hold the
    # row of the implementation checked before this one.
    rm -f "$csv"
    taskset -c "$CORE" "$dir/bench" --impl "$impl" --sizes 64 --reps 1 --warmup 0 --pmu off \
        --csv "$csv" > /dev/null
    if ! got=$(python3 - "$csv" "$impl" "$want" <<'EOF'
import csv, sys
path, impl, want = sys.argv[1:]
rows = list(csv.DictReader(open(path, newline="")))
got = " | ".join(f"{r['impl']}: {r['params']}" for r in rows)
print(got)
sys.exit(not (len(rows) == 1 and rows[0]["impl"] == impl and rows[0]["params"] == want))
EOF
    ); then
        log "control $dir: expected one row '$impl: $want', $csv has '$got'"
        exit 1
    fi
    echo "control build $dir: $got as expected" >> "$OUT/provenance.txt"
}

same_blocking_unroll() {  # step 05: v4 and v5 at v5's locked blocking, paired in one build
    local v4_now v5_now v4_want v5_want v4_flags v5_flags dir=build/unroll-$$
    v4_now=$(python3 scripts/tuned_flags.py v4 --params)
    v5_now=$(python3 scripts/tuned_flags.py v5 --params)
    if [[ $v4_now == "$v5_now" ]]; then
        log "step05 control: skipped (locked v4 and v5 already share identical blocking: $v5_now)"
        return 0
    fi
    v4_want=$(python3 scripts/tuned_flags.py v5 --as v4 --params)
    v5_want=$v5_now
    v4_flags=$(python3 scripts/tuned_flags.py v5 --as v4)
    v5_flags=$(python3 scripts/tuned_flags.py v5)
    log "step05 control: v4 at $v4_want (locked: $v4_now); v5 at $v5_want"
    control_build "$dir" "$v4_flags $v5_flags"
    control_params "$dir" avx2_gotoblas_pack "$v4_want"
    control_params "$dir" avx2_unroll "$v5_want"
    taskset -c "$CORE" "$dir/verify" --impl avx2_gotoblas_pack,avx2_unroll --threads 1 \
        >> "$OUT/verify.log"
    # Two processes (forward and reverse size order) without the blind plan: a contour.
    local R0=2 BATCH=auto DIAG=0 PLAN=0 BENCH="$dir/bench"
    paired_compare step05/same-blocking avx2_gotoblas_pack avx2_unroll
    rm -rf "$dir"
}

prefetch_ablation() {  # step 06: prefetch of the locked v6 by matrix group (contour)
    local d=$OUT/step06/ablation tag set a b pa pb flags want dir
    mkdir -p "$d"
    # A group = micro-kernel prefetch of A + packing prefetch of A (pfa+pka); B group likewise
    # (pfb+pkb). Each group at the locked distances, or the source defaults where the lock
    # turned it off.
    a=$(python3 scripts/tuned_flags.py v6 --get pfa)
    pa=$(python3 scripts/tuned_flags.py v6 --get pka)
    b=$(python3 scripts/tuned_flags.py v6 --get pfb)
    pb=$(python3 scripts/tuned_flags.py v6 --get pkb)
    local -a fallback=()
    (( a )) || { a=2; fallback+=("pfa=2"); }
    (( pa )) || { pa=1; fallback+=("pka=1"); }
    (( b )) || { b=2; fallback+=("pfb=2"); }
    (( pb )) || { pb=1; fallback+=("pkb=1"); }
    (( ${#fallback[@]} )) && log "step06 ablation: locked v6 disabled streams, substituting defaults (${fallback[*]})"
    local -a configs=(
        "off:pfa=0,pka=0,pfb=0,pkb=0,pfc=0"
        "a_group:pfa=$a,pka=$pa,pfb=0,pkb=0,pfc=0"
        "b_group:pfa=0,pka=0,pfb=$b,pkb=$pb,pfc=0"
        "ab:pfa=$a,pka=$pa,pfb=$b,pkb=$pb,pfc=0"
        "abc:pfa=$a,pka=$pa,pfb=$b,pkb=$pb,pfc=1"
    )
    for entry in "${configs[@]}"; do
        tag=${entry%%:*} set=${entry#*:} dir=build/ablation-$tag-$$
        log "step06 ablation: $tag ($set)"
        # Separate assignments, so a rejected value stops the script (set -e) instead of
        # silently building the defaults.
        flags=$(python3 scripts/tuned_flags.py v6 --set "$set")
        want=$(python3 scripts/tuned_flags.py v6 --set "$set" --params)
        control_build "$dir" "$flags"
        control_params "$dir" avx2_prefetch "$want"
        taskset -c "$CORE" "$dir/verify" --impl avx2_prefetch --threads 1 >> "$d/verify.log"
        # shellcheck disable=SC2086
        taskset -c "$CORE" "$dir/bench" --impl "avx2_prefetch:$tag" \
            --sizes "$SIZES" --threads 1 ${BENCH_EXTRA:-} --session "${OUT##*/}-ablation-$tag" \
            --csv "$d/summary.csv" --meta "$d/meta-$tag.json" > "$d/bench-$tag.txt"
        rm -rf "$dir"
    done
    python3 scripts/curve_report.py "$d/summary.csv" --order off,a_group,b_group,ab,abc \
        -o "$d/ablation.md" > /dev/null
    log "step06 ablation: $d/ablation.md"
}

fence_control() {  # step 07: v7 at locked params with schedule fence=0 vs fence=1 (contour)
    local d=$OUT/step07/fence-control nr entry tag set dir flags want
    nr=$(python3 scripts/tuned_flags.py v7 --get nr)
    if (( nr != 16 )); then
        log "step07 fence control: skipped (locked v7 nr=$nr; fence only applies when nr=16)"
        return 0
    fi
    mkdir -p "$d"
    local -a configs=("fence0:fence=0" "fence1:fence=1")
    for entry in "${configs[@]}"; do
        tag=${entry%%:*} set=${entry#*:} dir=build/v7-$tag-$$
        log "step07 control: $tag ($set)"
        flags=$(python3 scripts/tuned_flags.py v7 --set "$set")
        want=$(python3 scripts/tuned_flags.py v7 --set "$set" --params)
        control_build "$dir" "$flags"
        control_params "$dir" avx2_params_tuned "$want"
        taskset -c "$CORE" "$dir/verify" --impl avx2_params_tuned --threads 1 >> "$d/verify.log"
        # shellcheck disable=SC2086
        taskset -c "$CORE" "$dir/bench" --impl "avx2_params_tuned:$tag" \
            --sizes "$SIZES" --threads 1 ${BENCH_EXTRA:-} --session "${OUT##*/}-fence-$tag" \
            --csv "$d/summary.csv" --meta "$d/meta-$tag.json" > "$d/bench-$tag.txt"
        rm -rf "$dir"
    done
    python3 scripts/curve_report.py "$d/summary.csv" --order fence0,fence1 -o "$d/fence.md" > /dev/null
    log "step07 fence control: $d/fence.md"
}

same_shape_isa() {  # step 08: v7 and v8 at one common shape and blocking, paired in one build
    local nr mr mc nc fence v7_set v8_set v7_flags v8_flags v7_want v8_want dir=build/isa-$$
    nr=$(python3 scripts/tuned_flags.py v7 --get nr)
    mr=$(python3 scripts/tuned_flags.py v7 --get mr)
    mc=$(python3 scripts/tuned_flags.py v7 --get mc)
    nc=$(python3 scripts/tuned_flags.py v7 --get nc)
    fence=$(python3 scripts/tuned_flags.py v7 --get fence)
    if (( nr != 16 )); then  # v8 has no 8-wide tile: use 6x16 with v7's blocking
        mr=6 nr=16 mc=$(( mc / 6 * 6 > 6 ? mc / 6 * 6 : 6 )) nc=$(( nc / 16 * 16 > 16 ? nc / 16 * 16 : 16 ))
        # At 6x16 (two YMM groups) GCC spills accumulators without the fence: keep v7 spill-free.
        fence=1
    fi
    # v7 keeps its own fence (locked value at nr=16, else 1). v8 at nr=16 has a single ZMM group,
    # where the fence emits no code: fence=0 and fence=1 compile to the same v8 kernel.
    v7_set="mr=$mr,nr=$nr,mc=$mc,nc=$nc,fence=$fence"
    v8_set="mr=$mr,nr=$nr,mc=$mc,nc=$nc,fence=0"
    v7_flags=$(python3 scripts/tuned_flags.py v7 --set "$v7_set")
    v8_flags=$(python3 scripts/tuned_flags.py v7 --as v8 --set "$v8_set")
    v7_want=$(python3 scripts/tuned_flags.py v7 --set "$v7_set" --params)
    v8_want=$(python3 scripts/tuned_flags.py v7 --as v8 --set "$v8_set" --params)
    log "step08 control: v7 at $(tr ' ' '\n' <<< "$v7_flags" | grep -E '_(MR|NR|MC|NC|KC|SCHEDULE_FENCE)=' | paste -sd' ')"
    log "step08 control: v8 at $(tr ' ' '\n' <<< "$v8_flags" | grep -E '_(MR|NR|MC|NC|KC|SCHEDULE_FENCE)=' | paste -sd' ') (fence=0: no-op at nr=16)"
    control_build "$dir" "$v7_flags $v8_flags"
    control_params "$dir" avx2_params_tuned "$v7_want"
    control_params "$dir" avx512_params_tuned "$v8_want"
    taskset -c "$CORE" "$dir/verify" --impl avx2_params_tuned,avx512_params_tuned --threads 1 \
        >> "$OUT/verify.log"
    # Two processes (forward and reverse size order) without the blind plan: a contour.
    local R0=2 BATCH=auto DIAG=0 PLAN=0 BENCH="$dir/bench"
    paired_compare step08/same-shape avx2_params_tuned avx512_params_tuned
    rm -rf "$dir"
}

same_params_asm() {  # step 09: v8 and v9 at common 12x32 parameters, paired in one build
    local mr nr fence v8_now v9_now v8_want v9_want v8_flags v9_flags dir=build/asm-$$
    mr=$(python3 scripts/tuned_flags.py v8 --get mr)
    nr=$(python3 scripts/tuned_flags.py v8 --get nr)
    fence=$(python3 scripts/tuned_flags.py v8 --get fence)
    # 12x32 (two ZMM groups) spills an accumulator inside the FMA loop without the fence, while
    # 8x32 does not spill with either value: only a fence locked at 12x32 itself carries over.
    # Pass the same fence to v9 too, because v9's edge C path obeys SGEMM_V9_SCHEDULE_FENCE.
    (( mr == 12 && nr == 32 )) || fence=1
    v8_want=$(python3 scripts/tuned_flags.py v9 --as v8 --set "fence=$fence" --params)
    v9_want=$(python3 scripts/tuned_flags.py v9 --set "fence=$fence" --params)
    v8_now=$(python3 scripts/tuned_flags.py v8 --params)
    v9_now=$(python3 scripts/tuned_flags.py v9 --params)
    if [[ $v8_want == "$v8_now" && $v9_want == "$v9_now" ]]; then
        log "step09 control: skipped (locked v8 and v9 already share identical parameters: $v9_now)"
        return 0
    fi
    v8_flags=$(python3 scripts/tuned_flags.py v9 --as v8 --set "fence=$fence")
    v9_flags=$(python3 scripts/tuned_flags.py v9 --set "fence=$fence")
    log "step09 control: v8 at $v8_want (locked: $v8_now); v9 at $v9_want (locked: $v9_now)"
    control_build "$dir" "$v8_flags $v9_flags"
    control_params "$dir" avx512_params_tuned "$v8_want"
    control_params "$dir" avx512_asm "$v9_want"
    taskset -c "$CORE" "$dir/verify" --impl avx512_params_tuned,avx512_asm --threads 1 \
        >> "$OUT/verify.log"
    # Two processes (forward and reverse size order) without the blind plan: a contour.
    local R0=2 BATCH=auto DIAG=0 PLAN=0 BENCH="$dir/bench"
    paired_compare step09/same-params avx512_params_tuned avx512_asm
    rm -rf "$dir"
}

for st in "${steps[@]}"; do
    base=$(impl_of "${STEP_BASE[$st]}") new=$(impl_of "${STEP_NEW[$st]}")
    paired_compare "step$st" "$base" "$new"
    if [[ $CONTROLS == 1 && $st == 05 ]]; then same_blocking_unroll; fi
    if [[ $CONTROLS == 1 && $st == 06 ]]; then prefetch_ablation; fi
    if [[ $CONTROLS == 1 && $st == 07 ]]; then fence_control; fi
    if [[ $CONTROLS == 1 && $st == 08 ]]; then same_shape_isa; fi
    if [[ $CONTROLS == 1 && $st == 09 ]]; then same_params_asm; fi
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
        has_ci = bool(r.get("gain")) and bool(r.get("gain_lo")) and bool(r.get("gain_hi"))
        gain_s = f"{100 * float(r['gain']):+.2f}%" if has_ci else "—"
        ci_s = (f"[{100 * float(r['gain_lo']):+.2f}%, {100 * float(r['gain_hi']):+.2f}%]"
                if has_ci else "—" )
        freq_warn = " （配对频差超阈值）" if int(r.get("freq_blocks_over") or 0) > 0 else ""
        print(f"| {st} | {r['base']} → {r['new']} | {r['N']} | {r['processes']} | "
              f"{gain_s} | {ci_s} | {r['verdict']}{capped}{freq_warn} |")
EOF
