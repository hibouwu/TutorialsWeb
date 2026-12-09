#!/usr/bin/env bash
# Unattended 7-hour end-to-end experiment runner (docs/TONIGHT_7H_EXPERIMENT_PLAN.md).
set -euo pipefail

if [[ -z ${TONIGHT_INHIBITED:-} ]] && command -v systemd-inhibit >/dev/null 2>&1; then
    if systemd-inhibit --what=sleep:idle:handle-lid-switch --why="cpu-sgemm 7h overnight experiment suite" \
            --mode=block true 2>/dev/null; then
        TONIGHT_INHIBITED=1 exec systemd-inhibit --what=sleep:idle:handle-lid-switch \
            --why="cpu-sgemm 7h overnight experiment suite" --mode=block bash "$0" "$@"
    else
        echo "tonight_7h: WARNING handle-lid-switch inhibit rejected; keeping screen/lid open is required" >&2
        TONIGHT_INHIBITED=1 exec systemd-inhibit --what=sleep:idle \
            --why="cpu-sgemm 7h overnight experiment suite" --mode=block bash "$0" "$@"
    fi
fi

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
SKIP_PHASE0=${SKIP_PHASE0:-0}
SKIP_PHASE1=${SKIP_PHASE1:-0}
SKIP_PHASE2=${SKIP_PHASE2:-0}
SKIP_PHASE3=${SKIP_PHASE3:-0}
SKIP_PHASE4=${SKIP_PHASE4:-0}
RESUME_DIR=${RESUME_DIR:-}
export CORE QUICK

measurement_preflight tonight_7h

if [[ -n $RESUME_DIR ]]; then
    [[ -d $RESUME_DIR ]] || { echo "RESUME_DIR does not exist: $RESUME_DIR" >&2; exit 2; }
    SUITE_DIR=$RESUME_DIR
    python3 - "$SUITE_DIR/suite_manifest.json" "$QUICK" "$PREFLIGHT_FAILED" "$HOST" <<'EOF'
import json, sys
from pathlib import Path
mp, q, pf, host = Path(sys.argv[1]), sys.argv[2] == "1", int(sys.argv[3]) == 1, sys.argv[4]
if not mp.exists():
    sys.exit("RESUME_DIR rejected: missing suite_manifest.json")
m = json.loads(mp.read_text(encoding="utf-8"))
for k, val in (("quick", q), ("forced", pf), ("host", host)):
    if m.get(k) != val:
        sys.exit(f"RESUME_DIR rejected: manifest {k}={m.get(k)!r} != current {val!r}")
EOF
else
    STAMP=$(date +%Y%m%d-%H%M%S)
    SUITE_DIR="results/$HOST/tonight_7h/$STAMP"
    [[ $QUICK == 1 ]] && SUITE_DIR+="-QUICK"
    (( PREFLIGHT_FAILED )) && SUITE_DIR+="-FORCED"
    mkdir -p "$SUITE_DIR"
    python3 - "$SUITE_DIR/suite_manifest.json" "$QUICK" "$PREFLIGHT_FAILED" "$HOST" "$CORE" <<'EOF'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "quick": sys.argv[2] == "1",
    "forced": int(sys.argv[3]) == 1,
    "host": sys.argv[4],
    "core": sys.argv[5],
}, indent=2), encoding="utf-8")
EOF
fi

mkdir -p "$SUITE_DIR/search_1t" "$SUITE_DIR/search_mt" "$SUITE_DIR/heatmaps" "$SUITE_DIR/phase0_aa" \
         "$SUITE_DIR/phase2" "$SUITE_DIR/phase4" "$SUITE_DIR/work"
DONE_FILE="$SUITE_DIR/COMPLETED_STEPS.txt"
FAIL_FILE="$SUITE_DIR/FAILED_STEPS.txt"
touch "$DONE_FILE" "$FAIL_FILE"
SUITE_LOG="$SUITE_DIR/tonight_7h.log"

cleanup_tonight() {
    (( ${#EXP_TMP[@]} )) && rm -rf -- "${EXP_TMP[@]}"
}
trap cleanup_tonight EXIT

LOCK_OPT=()
if [[ $QUICK != 1 ]] && (( ! PREFLIGHT_FAILED )); then
    LOCK_OPT=(--lock)
else
    export ALLOW_DEFAULTS=${ALLOW_DEFAULTS:-1}
fi

tlog() {
    echo "[$(date --iso-8601=seconds)] [tonight_7h] $*" | tee -a "$SUITE_LOG"
}

step_done() {
    local name=$1 check_path=${2:-}
    grep -Fxq "$name" "$DONE_FILE" || return 1
    if [[ -n $check_path && ! -e $check_path ]]; then
        tlog "resume notice: $name missing expected artifact $check_path; rerunning"
        return 1
    fi
    return 0
}

mark_done() {
    grep -Fxq "$1" "$DONE_FILE" || echo "$1" >> "$DONE_FILE"
}

run_optional_step() {
    local step_name=$1 out_path=$2
    shift 2
    if step_done "$step_name" "$out_path"; then
        tlog "$step_name: skipped (RESUME_DIR checkpoint)"
        return 0
    fi
    rm -rf "$out_path"
    if EXP_OUT="$out_path" "$@"; then
        mark_done "$step_name"
        return 0
    else
        local rc=$?
        tlog "ERROR: $step_name failed with rc=$rc (recorded in FAILED_STEPS.txt; continuing suite)"
        echo "$step_name (rc=$rc)" >> "$FAIL_FILE"
        return 1
    fi
}

# ---- Phase 0: clean build, verify across all topologies, and 8T(4+4) + 16T(8+8) A/A -----
if [[ $SKIP_PHASE0 != 1 ]]; then
    if ! step_done "phase0_verify" "$SUITE_DIR/phase0_verify.log"; then
        tlog "Phase 0: building build/ and running cross-topology verify"
        cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
            -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF \
            > "$SUITE_DIR/phase0_build.log" 2>&1
        cmake --build build -j >> "$SUITE_DIR/phase0_build.log" 2>&1
        : > "$SUITE_DIR/phase0_verify.log"
        taskset -c "$CORE" ./build/verify --impl all --threads 1 >> "$SUITE_DIR/phase0_verify.log"
        for pair in "0-1:2" "0-3:4" "0-7:8" "0-3,8-11:8" "0-15:16"; do
            cpus=${pair%%:*} thr=${pair#*:}
            taskset -c "$cpus" ./build/verify --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,openblas \
                --threads "$thr" >> "$SUITE_DIR/phase0_verify.log"
        done
        mark_done "phase0_verify"
    else
        tlog "Phase 0 verify: skipped (RESUME_DIR checkpoint)"
    fi

    aa_r0=12; aa_sizes="1024,2048,3072"; aa_extra=""
    if [[ $QUICK == 1 ]]; then
        aa_r0=2; aa_sizes="512,1024"; aa_extra="--warmup 1 --reps 3"
    fi
    for item in "8T_4p4:0-3,8-11:8" "16T_8p8:0-15:16"; do
        IFS=: read -r tag cpus thr <<< "$item"
        st="phase0_aa_$tag"
        aa_dir="$SUITE_DIR/phase0_aa/$tag"
        if step_done "$st" "$aa_dir/ci.csv"; then
            tlog "Phase 0 A/A $tag: skipped (RESUME_DIR checkpoint)"
            continue
        fi
        rm -rf "$aa_dir"
        mkdir -p "$aa_dir"
        tlog "Phase 0 A/A calibration & zero check: $tag (cpus=$cpus T=$thr)"
        OPENBLAS_CORETYPE=Cooperlake taskset -c "$cpus" ./build/bench \
            --impl openblas:A1,openblas:A2 --design abba --blocks 1 --reps 3 --warmup 2 \
            --sizes "$aa_sizes" --threads "$thr" --meta "$aa_dir/cal-meta.json" > "$aa_dir/cal.txt" 2>&1
        ktab=$(freeze_k "$aa_dir/cal-meta.json")
        echo "$ktab" > "$aa_dir/k-table.txt"
        rev_sz=$(tr , '\n' <<< "$aa_sizes" | tac | paste -sd, -)
        for ((s = 1; s <= aa_r0; ++s)); do
            ord=$aa_sizes; (( s % 2 == 0 )) && ord=$rev_sz
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Cooperlake taskset -c "$cpus" ./build/bench \
                --impl openblas:A1,openblas:A2 --design abba --blocks 2 --batch "$ktab" \
                --sizes "$ord" --threads "$thr" ${aa_extra} --session "aa-$tag" \
                --raw "$aa_dir/raw.csv" --csv "$aa_dir/summary.csv" \
                --meta "$aa_dir/meta-$s.json" > "$aa_dir/bench-$s.txt" 2>&1
        done
        if python3 -B scripts/tier2_ci.py "$aa_dir/raw.csv" --meta "$aa_dir"/meta-*.json \
                --base A1 --new A2 --threshold 0.005 --confidence 0.95 \
                --csv "$aa_dir/ci.csv" | tee "$aa_dir/ci.txt"; then
            if grep -qE "verdict: (superior|inferior)" "$aa_dir/ci.txt"; then
                tlog "WARNING: Phase 0 A/A $tag detected non-zero bias (see $aa_dir/ci.txt)"
                echo "phase0_aa_$tag (bias_detected)" >> "$FAIL_FILE"
            fi
        else
            tlog "WARNING: Phase 0 A/A $tag CI returned non-zero (see $aa_dir/ci.txt)"
            echo "phase0_aa_$tag (ci_nonzero)" >> "$FAIL_FILE"
        fi
        mark_done "$st"
    done
fi

# ---- Phase 1: Single-core structured sweep & heatmap data (v5..v9) -----------------------
if [[ $SKIP_PHASE1 != 1 ]]; then
    WORK_1T="$SUITE_DIR/work/1t"
    EXP_TMP+=("$WORK_1T")
    for v in v5 v6 v7 v8 v9; do
        if step_done "phase1_$v" "$SUITE_DIR/search_1t/$v/checkpoint.json"; then
            tlog "Phase 1 ($v): skipped (RESUME_DIR checkpoint)"
            continue
        fi
        tlog "Phase 1 ($v): starting structured heatmap sweep"
        args=(--mode 1t --version "$v" --out "$SUITE_DIR/search_1t/$v" --work "$WORK_1T"
              --core "$CORE" --resume ${LOCK_OPT[@]+"${LOCK_OPT[@]}"})
        [[ $QUICK == 1 ]] && args+=(--quick)
        python3 scripts/heatmap_sweep.py "${args[@]}"
        mark_done "phase1_$v"
    done
    rm -rf "$WORK_1T"
    if ! step_done "phase1_snapshot" "$SUITE_DIR/sgemm_tuned.phase1.h"; then
        cp src/sgemm_tuned.h "$SUITE_DIR/sgemm_tuned.phase1.h"
        mark_done "phase1_snapshot"
    fi
fi

# ---- Phase 2: Single-core paired_1t, PMU profiles, and curve_1t -------------------------
if [[ $SKIP_PHASE2 != 1 ]]; then
    run_optional_step "phase2_paired_1t" "$SUITE_DIR/phase2/paired_1t" ./experiments/paired_1t.sh || true
    for v in v5 v6 v7 v8 v9; do
        run_optional_step "phase2_profile_$v" "$SUITE_DIR/phase2/profile_$v" ./experiments/profile.sh "$v" || true
    done
    run_optional_step "phase2_curve_1t" "$SUITE_DIR/phase2/curve_1t" \
        env IMPLS="avx2_gotoblas_pack,avx2_unroll,avx2_prefetch,avx2_params_tuned,avx512_params_tuned,avx512_asm,openblas_avx2,openblas" \
        ./experiments/curve_1t.sh || true
fi

# ---- Phase 3: Multi-core structured MC x NC sweep (v10..v13) -----------------------------
if [[ $SKIP_PHASE3 != 1 ]]; then
    if ! step_done "phase3_search_mt" "$SUITE_DIR/search_mt/locked_mt.json"; then
        WORK_MT="$SUITE_DIR/work/mt"
        EXP_TMP+=("$WORK_MT")
        tlog "Phase 3: starting multi-core heatmap sweep (v10..v13 across 8+0, 4+4, 16T)"
        args=(--mode mt --versions v10,v11,v12,v13 --out "$SUITE_DIR/search_mt"
              --work "$WORK_MT" --resume ${LOCK_OPT[@]+"${LOCK_OPT[@]}"})
        [[ $QUICK == 1 ]] && args+=(--quick)
        python3 scripts/heatmap_sweep.py "${args[@]}"
        rm -rf "$WORK_MT"
        mark_done "phase3_search_mt"
    else
        tlog "Phase 3: skipped (RESUME_DIR checkpoint)"
    fi
    if ! step_done "phase3_snapshot" "$SUITE_DIR/sgemm_tuned.phase3.h"; then
        cp src/sgemm_tuned.h "$SUITE_DIR/sgemm_tuned.phase3.h"
        mark_done "phase3_snapshot"
    fi
fi

# ---- Phase 4: curve_mt, paired_mt, 43 heatmaps, final report -----------------------------
if [[ $SKIP_PHASE4 != 1 ]]; then
    LOCKED_MT_PATH="$SUITE_DIR/search_mt/locked_mt.json"
    run_optional_step "phase4_curve_mt" "$SUITE_DIR/phase4/curve_mt" \
        env LOCKED_MT="$LOCKED_MT_PATH" ./experiments/curve_mt.sh || true
    run_optional_step "phase4_paired_mt" "$SUITE_DIR/phase4/paired_mt" \
        env LOCKED_MT="$LOCKED_MT_PATH" ./experiments/paired_mt.sh || true

    if ! step_done "phase4_heatmaps" "$SUITE_DIR/heatmaps/FINAL_TUNED_PARAMETERS.md"; then
        tlog "Phase 4: generating all 43 heatmaps (.png + .svg) and FINAL_TUNED_PARAMETERS.md"
        pargs=(--search-1t-root "$SUITE_DIR/search_1t" --search-mt-dir "$SUITE_DIR/search_mt"
               --out "$SUITE_DIR/heatmaps")
        [[ $QUICK != 1 ]] && pargs+=(--strict-complete)
        python3 scripts/plot_heatmaps.py "${pargs[@]}"
        mark_done "phase4_heatmaps"
    else
        tlog "Phase 4 heatmaps: skipped (RESUME_DIR checkpoint)"
    fi
fi

# ---- Generate TONIGHT_OVERVIEW.md --------------------------------------------------------
python3 - "$SUITE_DIR" <<'EOF'
from pathlib import Path
import sys

sd = Path(sys.argv[1])
done = [x for x in (sd / "COMPLETED_STEPS.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
fails = [x for x in (sd / "FAILED_STEPS.txt").read_text(encoding="utf-8").splitlines() if x.strip()]

lines = [
    "# Tonight 7-Hour Overnight Experiment Suite Overview",
    "",
    f"- Suite directory: `{sd}`",
    f"- Completed steps ({len(done)}): {', '.join(done)}",
    f"- Failed/warned steps ({len(fails)}): {', '.join(fails) if fails else 'none'}",
    "",
    "## Linked Phase Directories",
    f"- `phase2/paired_1t`: `{sd / 'phase2' / 'paired_1t'}`",
    f"- `phase2/curve_1t`: `{sd / 'phase2' / 'curve_1t'}`",
    f"- `phase4/curve_mt`: `{sd / 'phase4' / 'curve_mt'}`",
    f"- `phase4/paired_mt`: `{sd / 'phase4' / 'paired_mt'}`",
    f"- `heatmaps`: `{sd / 'heatmaps'}`",
]

for sub in (sd / "heatmaps" / "FINAL_TUNED_PARAMETERS.md",
            sd / "heatmaps" / "HEATMAP_INDEX.md"):
    if sub.exists():
        lines.extend(["", sub.read_text(encoding="utf-8")])

for label, ov in (("paired_1t", sd / "phase2" / "paired_1t" / "overview.md"),
                  ("paired_mt", sd / "phase4" / "paired_mt" / "overview.md")):
    if ov.exists():
        lines.extend(["", f"## {label} Overview", "", ov.read_text(encoding="utf-8")])

(sd / "TONIGHT_OVERVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
EOF

tlog "tonight_7h completed! Overview: $SUITE_DIR/TONIGHT_OVERVIEW.md"
tlog "Heatmaps & final tables: $SUITE_DIR/heatmaps/"
if [[ -s $FAIL_FILE ]]; then
    tlog "WARNING: some steps recorded errors/warnings in $FAIL_FILE"
fi
tlog "Remember to run: sudo ./scripts/restore_env.sh"
