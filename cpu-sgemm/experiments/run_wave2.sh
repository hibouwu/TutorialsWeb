#!/usr/bin/env bash
# Unattended end-to-end Wave 2 (single-core v5-v9) batch runner:
#   1. Parameter search & locking into src/sgemm_tuned.h: v5 -> v6 -> v7 -> v8 -> v9
#   2. Tier 2 ABBA paired confirmation + all 5 internal controls: paired_1t.sh
#      (05, 06, 07, ref_avx2 [v7 vs openblas_avx2], 08, 09, ref [v9 vs openblas],
#       ref_zen [v9 vs openblas_avx2])
#   3. Bottleneck PMU profiling (G1-G8): profile.sh for v5, v6, v7, v8, v9
#   4. Fast-group 10-size Tier 1 curve scan (v4..v9 + openblas_avx2 + openblas): curve_1t.sh
#
# Run under measure.sh from a clean TTY after locking frequency to 2401 MHz:
#   sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh
#   ./scripts/measure.sh ./experiments/run_wave2.sh
#
# Settings (environment):
#   VERSIONS (v5,v6,v7,v8,v9), SKIP_LOCKED (0; set 1 to resume and skip already-locked versions),
#   RUN_PAIRED (1), RUN_PROFILE (1), RUN_CURVE (1), CORE (2), QUICK (0), FORCE (0).
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/preflight.sh

VERSIONS=${VERSIONS:-v5,v6,v7,v8,v9}
SKIP_LOCKED=${SKIP_LOCKED:-0}
RUN_PAIRED=${RUN_PAIRED:-1}
RUN_PROFILE=${RUN_PROFILE:-1}
RUN_CURVE=${RUN_CURVE:-1}
CORE=${CORE:-2}
QUICK=${QUICK:-0}
export CORE QUICK

# Fail fast before starting a multi-hour batch if preflight conditions are not met.
measurement_preflight wave2

HOST=$(hostname)
STAMP=$(date +%Y%m%d-%H%M%S)
SUITE_DIR="results/$HOST/wave2/$STAMP"
[[ $QUICK == 1 ]] && SUITE_DIR+="-QUICK"
(( PREFLIGHT_FAILED )) && SUITE_DIR+="-FORCED"
mkdir -p "$SUITE_DIR"
SUITE_LOG="$SUITE_DIR/wave2.log"

wlog() {
    echo "[$(date --iso-8601=seconds)] [wave2] $*" | tee -a "$SUITE_LOG"
}

declare -A IMPL_OF=(
    [v5]=avx2_unroll [v6]=avx2_prefetch [v7]=avx2_params_tuned
    [v8]=avx512_params_tuned [v9]=avx512_asm
)

is_locked() {
    local v=$1
    grep -q "^/\* BEGIN $v: ${IMPL_OF[$v]};" src/sgemm_tuned.h &&
        python3 scripts/tuned_flags.py "$v" >/dev/null 2>&1
}

IFS=, read -ra ver_list <<< "$VERSIONS"
wlog "starting Wave 2 batch in $SUITE_DIR (VERSIONS=$VERSIONS SKIP_LOCKED=$SKIP_LOCKED QUICK=$QUICK)"

# ---- Phase 1: Parameter search & lock (v5 -> v9) ----------------------------------------
for v in "${ver_list[@]}"; do
    [[ -n ${IMPL_OF[$v]:-} ]] || { echo "run_wave2.sh: unsupported version '$v' (expected v5..v9)" >&2; exit 2; }
    if [[ $SKIP_LOCKED == 1 ]] && is_locked "$v"; then
        wlog "phase 1 (search $v): skipped (already locked: $(python3 scripts/tuned_flags.py "$v" --params))"
        continue
    fi
    wlog "phase 1 (search $v): starting ./experiments/search.sh $v"
    ./experiments/search.sh "$v"
    if [[ $QUICK != 1 ]] && (( ! PREFLIGHT_FAILED )); then
        wlog "phase 1 (search $v): locked $(python3 scripts/tuned_flags.py "$v" --params)"
    else
        wlog "phase 1 (search $v): done (QUICK/FORCED: not locked)"
    fi
done

# Under QUICK=1 or FORCE=1, search.sh intentionally leaves sgemm_tuned.h unlocked; allow defaults
# for downstream smoke checks so QUICK=1 FORCE=1 ./experiments/run_wave2.sh exercises all phases.
if [[ $QUICK == 1 ]] || (( PREFLIGHT_FAILED )); then
    export ALLOW_DEFAULTS=${ALLOW_DEFAULTS:-1}
fi

# ---- Phase 2: Tier 2 ABBA paired comparisons + internal controls -------------------------
if [[ $RUN_PAIRED == 1 ]]; then
    wlog "phase 2 (paired_1t): starting ./experiments/paired_1t.sh"
    ./experiments/paired_1t.sh
    latest_paired=$(ls -dt "results/$HOST/paired_1t"/* 2>/dev/null | head -1 || true)
    wlog "phase 2 (paired_1t): finished ($latest_paired)"
fi

# ---- Phase 3: Bottleneck PMU profiles (G1-G8) --------------------------------------------
if [[ $RUN_PROFILE == 1 ]]; then
    for v in "${ver_list[@]}"; do
        wlog "phase 3 (profile $v): starting ./experiments/profile.sh $v"
        ./experiments/profile.sh "$v"
        latest_prof=$(ls -dt "results/$HOST/profile/$v"/* 2>/dev/null | head -1 || true)
        wlog "phase 3 (profile $v): finished ($latest_prof)"
    done
fi

# ---- Phase 4: Fast-group 10-size Tier 1 curve scan (v4..v9 + both OpenBLAS references) ---
if [[ $RUN_CURVE == 1 ]]; then
    WAVE2_CURVE_IMPLS="avx2_gotoblas_pack,avx2_unroll,avx2_prefetch,avx2_params_tuned,avx512_params_tuned,avx512_asm,openblas_avx2,openblas"
    wlog "phase 4 (curve_1t fast+wave2): starting IMPLS=$WAVE2_CURVE_IMPLS ./experiments/curve_1t.sh"
    IMPLS="$WAVE2_CURVE_IMPLS" ./experiments/curve_1t.sh
    latest_curve=$(ls -dt "results/$HOST/curve_1t"/* 2>/dev/null | head -1 || true)
    wlog "phase 4 (curve_1t fast+wave2): finished ($latest_curve)"
fi

cp src/sgemm_tuned.h "$SUITE_DIR/sgemm_tuned.after.h"
wlog "all Wave 2 phases completed successfully. Locked header snapshot saved in $SUITE_DIR/sgemm_tuned.after.h"
