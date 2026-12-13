#!/usr/bin/env bash
# Unattended ~6-Hour End-to-End Modern & Re-verification SGEMM Suite (docs/MODERN_6H_SUITE_PLAN.md):
#   Phase 0 (~10 min): Clean build, cross-ISA/cross-topology verify (AVX-512, AVX2, scalar, NT),
#                      and 1T / 8T(4+4) / 16T(8+8) 12-process ABBA A/A zero-bias instrument checks
#   Phase 1 (~68 min): Same-day static baseline re-verification (`v7..v13` vs matched OpenBLAS)
#                      + single-core mechanism ablations (`S1` FP scheduler, `S2` 2M THP, `S3` SIMD pack)
#   Phase 2 (~50 min): Structured runtime-JIT & modern mechanism parameter sweep (`v14..v18`, 21 stages,
#                      2222 processes, zero recompilations, atomic per-stage checkpoint)
#   Phase 3 (~162 min): Full fair multi-backend Tier 2 paired confirmations (`exp14..exp18`, 52 CI tables
#                       across AVX-512 Cooperlake, OpenBLAS Zen MT, serial openblas_avx2, and strict AVX2 MT)
#   Phase 4 (~65 min): Full 1T & multi-topology scaling curves (`32..6144`), modern PMU counter proofs,
#                      21 `.png` + `.svg` heatmap pairs, and strict `MODERN_OVERVIEW.md` synthesis
#
# Formal 7:00 AM locked-frequency TTY invocation:
#   sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh
#   ./scripts/measure.sh ./experiments/run_modern_suite.sh
#
# Resume an interrupted run:
#   RESUME_DIR=results/<host>/modern_suite/<stamp> ./scripts/measure.sh ./experiments/run_modern_suite.sh
#
# Fast end-to-end smoke rehearsal (~4-5 min):
#   QUICK=1 FORCE=1 ./experiments/run_modern_suite.sh
set -euo pipefail

if [[ -z ${MODERN_SUITE_INHIBITED:-} ]] && command -v systemd-inhibit >/dev/null 2>&1; then
    if systemd-inhibit --what=sleep:idle:handle-lid-switch \
            --why="cpu-sgemm 6h modern & reverify experiment suite" --mode=block true 2>/dev/null; then
        MODERN_SUITE_INHIBITED=1 exec systemd-inhibit --what=sleep:idle:handle-lid-switch \
            --why="cpu-sgemm 6h modern & reverify experiment suite" --mode=block bash "$0" "$@"
    else
        echo "run_modern_suite: WARNING handle-lid-switch inhibit rejected; keep lid/screen open" >&2
        MODERN_SUITE_INHIBITED=1 exec systemd-inhibit --what=sleep:idle \
            --why="cpu-sgemm 6h modern & reverify experiment suite" --mode=block bash "$0" "$@"
    fi
fi

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
SKIP_PHASE0=${SKIP_PHASE0:-0}
SKIP_PHASE1=${SKIP_PHASE1:-0}
SKIP_PHASE2=${SKIP_PHASE2:-0}
SKIP_PHASE3=${SKIP_PHASE3:-0}
SKIP_PHASE4=${SKIP_PHASE4:-0}
RESUME_DIR=${RESUME_DIR:-}
ALLOW_SOURCE_DRIFT=${ALLOW_SOURCE_DRIFT:-0}
export CORE QUICK

measurement_preflight run_modern_suite

SRC_FINGERPRINT=$(python3 - <<'EOF'
import hashlib
from pathlib import Path

h = hashlib.sha256()
files = [Path("CMakeLists.txt")]
for d in ("include", "src", "bench"):
    files.extend(sorted(p for p in Path(d).rglob("*") if p.is_file()))
for p in files:
    h.update(str(p).encode("utf-8") + b"\0")
    h.update(p.read_bytes() + b"\0")
print(h.hexdigest())
EOF
)
GIT_HEAD=$(git rev-parse HEAD)

if [[ -n $RESUME_DIR ]]; then
    [[ -d $RESUME_DIR ]] || { echo "RESUME_DIR does not exist: $RESUME_DIR" >&2; exit 2; }
    SUITE_DIR=$RESUME_DIR
    python3 - "$SUITE_DIR/suite_manifest.json" "$QUICK" "$PREFLIGHT_FAILED" "$HOST" "$CORE" \
        "$SRC_FINGERPRINT" "$ALLOW_SOURCE_DRIFT" <<'EOF'
import json, sys
from pathlib import Path
mp = Path(sys.argv[1])
q, pf, host, core = sys.argv[2] == "1", int(sys.argv[3]) == 1, sys.argv[4], sys.argv[5]
src_fp, allow_drift = sys.argv[6], sys.argv[7] == "1"
if not mp.exists():
    sys.exit("RESUME_DIR rejected: missing suite_manifest.json")
m = json.loads(mp.read_text(encoding="utf-8"))
for k, val in (("quick", q), ("forced", pf), ("host", host), ("core", core)):
    if m.get(k) != val:
        sys.exit(f"RESUME_DIR rejected: manifest {k}={m.get(k)!r} != current {val!r}")
if m.get("src_fingerprint") and m.get("src_fingerprint") != src_fp:
    if not allow_drift:
        sys.exit(
            "RESUME_DIR rejected: C/CMake source tree changed since suite_manifest.json was created "
            "(set ALLOW_SOURCE_DRIFT=1 only if intentional)"
        )
    print("WARNING: ALLOW_SOURCE_DRIFT=1 continuing despite C/CMake source change", file=sys.stderr)
EOF
else
    STAMP=$(date +%Y%m%d-%H%M%S)
    SUITE_DIR="results/$HOST/modern_suite/$STAMP"
    [[ $QUICK == 1 ]] && SUITE_DIR+="-QUICK"
    (( PREFLIGHT_FAILED )) && SUITE_DIR+="-FORCED"
    mkdir -p "$SUITE_DIR"
    python3 - "$SUITE_DIR/suite_manifest.json" "$QUICK" "$PREFLIGHT_FAILED" "$HOST" "$CORE" \
        "$GIT_HEAD" "$SRC_FINGERPRINT" <<'EOF'
import json, sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "quick": sys.argv[2] == "1",
    "forced": int(sys.argv[3]) == 1,
    "host": sys.argv[4],
    "core": sys.argv[5],
    "git_head": sys.argv[6],
    "src_fingerprint": sys.argv[7],
}, indent=2), encoding="utf-8")
EOF
fi

mkdir -p "$SUITE_DIR/phase0_aa" "$SUITE_DIR/search_modern" "$SUITE_DIR/heatmaps"
DONE_FILE="$SUITE_DIR/COMPLETED_STEPS.txt"
FAIL_FILE="$SUITE_DIR/FAILED_STEPS.txt"
touch "$DONE_FILE"
: > "$FAIL_FILE"
SUITE_LOG="$SUITE_DIR/suite.log"

cleanup_suite() {
    local rc=$?
    if (( ${#EXP_TMP[@]} )); then
        rm -rf -- "${EXP_TMP[@]}"
    fi
    return "$rc"
}
trap cleanup_suite EXIT

mlog() {
    echo "[$(date --iso-8601=seconds)] [modern_suite] $*" | tee -a "$SUITE_LOG"
}

unmark_done() {
    local name=$1
    python3 - "$DONE_FILE" "$name" <<'EOF'
import sys
from pathlib import Path
p, target = Path(sys.argv[1]), sys.argv[2]
if p.exists():
    kept = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and ln.strip() != target]
    p.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
EOF
}

step_done() {
    local name=$1
    grep -Fxq "$name" "$DONE_FILE" || return 1
    if python3 scripts/verify_modern_suite.py "$SUITE_DIR" --quick "$QUICK" --r0 "${R0:-}" --step "$name" \
            >> "$SUITE_LOG" 2>&1; then
        return 0
    fi
    mlog "resume notice: $name failed full step verification; removing stale completion mark and rerunning"
    unmark_done "$name"
    return 1
}

mark_done() {
    grep -Fxq "$1" "$DONE_FILE" || echo "$1" >> "$DONE_FILE"
}

build_clean_release() {
    local log_path=$1
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
        -DUSE_OPENBLAS=ON -DENABLE_OPENMP=ON \
        -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF \
        > "$log_path" 2>&1
    cmake --build build -j >> "$log_path" 2>&1
}

run_exp_step() {
    local step_name=$1 out_path=$2
    shift 2
    if step_done "$step_name"; then
        mlog "$step_name: skipped (RESUME_DIR full-artifact check passed)"
        return 0
    fi
    rm -rf "$out_path"
    mlog ">>> Starting $step_name -> $out_path"
    if EXP_OUT="$out_path" "$@"; then
        if python3 scripts/verify_modern_suite.py "$SUITE_DIR" --quick "$QUICK" --r0 "${R0:-}" --step "$step_name" \
                >> "$SUITE_LOG" 2>&1; then
            mark_done "$step_name"
            mlog "<<< Finished $step_name"
            return 0
        else
            mlog "ERROR: $step_name exited 0 but failed artifact contract check"
            echo "$step_name (artifact_contract_failed)" >> "$FAIL_FILE"
            return 1
        fi
    else
        local rc=$?
        mlog "ERROR: $step_name failed with rc=$rc (recorded in FAILED_STEPS.txt)"
        echo "$step_name (rc=$rc)" >> "$FAIL_FILE"
        return 1
    fi
}

# ==================== PHASE 0: Clean Build, Cross-ISA Verify & A/A Checks ====================
if [[ $SKIP_PHASE0 != 1 ]]; then
    if ! step_done "phase0_verify"; then
        mlog "Phase 0: clean Release build and cross-ISA / cross-topology numerical verification"
        build_clean_release "$SUITE_DIR/phase0_build.log"
        exp_provenance "$SUITE_DIR/provenance.txt" build
        : > "$SUITE_DIR/phase0_verify.log"
        taskset -c "$CORE" ./build/verify --impl all --threads 1 >> "$SUITE_DIR/phase0_verify.log"
        SGEMM_JIT_ISA=avx2 taskset -c "$CORE" ./build/verify \
            --impl jit_1t,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
            --threads 1 >> "$SUITE_DIR/phase0_verify.log"
        SGEMM_JIT_ISA=scalar taskset -c "$CORE" ./build/verify \
            --impl jit_1t,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
            --sizes 17,64,129 --threads 1 >> "$SUITE_DIR/phase0_verify.log"
        for pair in "0-1:2" "0-3:4" "0-7:8" "0-3,8-11:8" "0-7,8-9:10" "0-15:16"; do
            cpus=${pair%%:*} thr=${pair#*:}
            taskset -c "$cpus" ./build/verify \
                --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt,openblas \
                --threads "$thr" >> "$SUITE_DIR/phase0_verify.log"
        done
        SGEMM_JIT_ISA=avx2 taskset -c 0-15 ./build/verify \
            --impl omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
            --sizes 64,65,513 --threads 16 >> "$SUITE_DIR/phase0_verify.log"
        SGEMM_NT_THRESHOLD_BYTES=4096 taskset -c 0-15 ./build/verify \
            --impl omp_prepack_nt --sizes 64,65,256,512 --threads 16 >> "$SUITE_DIR/phase0_verify.log"
        mark_done "phase0_verify"
    else
        mlog "phase0_verify: skipped (RESUME_DIR full-artifact check passed)"
        build_clean_release "$SUITE_DIR/phase0_resume_build.log"
    fi

    aa_r0=12; aa_blocks=2; aa_extra="--warmup 2 --reps 10"
    aa_sz_1t="512,1024,1536"; aa_sz_mt="1024,2048,3072"
    if [[ $QUICK == 1 ]]; then
        aa_r0=2; aa_blocks=1; aa_extra="--warmup 1 --reps 3"
        aa_sz_1t="512,1024"; aa_sz_mt="512,1024"
    fi
    for item in "1T:$CORE:1:$aa_sz_1t" "8T_4p4:0-3,8-11:8:$aa_sz_mt" "16T_8p8:0-15:16:$aa_sz_mt"; do
        IFS=: read -r tag cpus thr aa_sizes <<< "$item"
        st="phase0_aa_$tag"
        aa_dir="$SUITE_DIR/phase0_aa/$tag"
        if step_done "$st"; then
            mlog "$st: skipped (RESUME_DIR full-artifact check passed)"
            continue
        fi
        rm -rf "$aa_dir"
        mkdir -p "$aa_dir"
        mlog "Phase 0 A/A zero-bias check: $tag (cpus=$cpus T=$thr R=$aa_r0)"
        OPENBLAS_CORETYPE=Cooperlake timeout --kill-after=15s 600s taskset -c "$cpus" ./build/bench \
            --impl openblas:A1,openblas:A2 --design abba --blocks 1 --reps 2 --warmup 1 \
            --sizes "$aa_sizes" --threads "$thr" --meta "$aa_dir/cal-meta.json" > "$aa_dir/cal.txt" 2>&1
        ktab=$(freeze_k "$aa_dir/cal-meta.json")
        echo "$ktab" > "$aa_dir/k-table.txt"
        rev_sz=$(tr , '\n' <<< "$aa_sizes" | tac | paste -sd, -)
        for ((s = 1; s <= aa_r0; ++s)); do
            ord=$aa_sizes; (( s % 2 == 0 )) && ord=$rev_sz
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Cooperlake timeout --kill-after=15s 600s taskset -c "$cpus" ./build/bench \
                --impl openblas:A1,openblas:A2 --design abba --blocks "$aa_blocks" --batch "$ktab" \
                --sizes "$ord" --threads "$thr" ${aa_extra} --session "aa-$tag" \
                --raw "$aa_dir/raw.csv" --csv "$aa_dir/summary.csv" \
                --meta "$aa_dir/meta-$s.json" > "$aa_dir/bench-$s.txt" 2>&1
        done
        if python3 -B scripts/tier2_ci.py "$aa_dir/raw.csv" --meta "$aa_dir"/meta-*.json \
                --base A1 --new A2 --threshold 0.005 --confidence 0.95 \
                --csv "$aa_dir/ci.csv" | tee "$aa_dir/ci.txt"; then
            if python3 scripts/verify_modern_suite.py "$SUITE_DIR" --quick "$QUICK" --r0 "$aa_r0" --step "$st" \
                    >> "$SUITE_LOG" 2>&1; then
                mark_done "$st"
            else
                mlog "ERROR: $st failed formal A/A zero-bias gate (>0.5% bias detected; aborting suite)"
                echo "$st (bias_detected)" >> "$FAIL_FILE"
                exit 1
            fi
        else
            mlog "ERROR: $st tier2_ci.py returned non-zero (aborting suite)"
            echo "$st (ci_nonzero)" >> "$FAIL_FILE"
            exit 1
        fi
    done
fi

# ==================== PHASE 1: Static Baseline Re-Verification + S1/S2/S3 ====================
if [[ $SKIP_PHASE1 != 1 ]]; then
    run_exp_step "phase1_reverify_static" "$SUITE_DIR/phase1_reverify_static" \
        ./experiments/exp_reverify_static.sh || true
    run_exp_step "phase1_s1_acc_scheduler" "$SUITE_DIR/phase1_s1_acc_scheduler" \
        ./experiments/exp_s1_acc_scheduler.sh || true
    run_exp_step "phase1_s2_hugepage_ws" "$SUITE_DIR/phase1_s2_hugepage_ws" \
        ./experiments/exp_s2_hugepage_ws.sh || true
    run_exp_step "phase1_s3_simd_pack" "$SUITE_DIR/phase1_s3_simd_pack" \
        ./experiments/exp_s3_simd_pack.sh || true
fi

# ==================== PHASE 2: Structured Modern Parameter Search (21 Stages) ================
if [[ $SKIP_PHASE2 != 1 ]]; then
    if ! step_done "phase2_modern_sweep"; then
        mlog "Phase 2: running 21-stage transactional runtime-JIT & modern mechanism sweep"
        build_clean_release "$SUITE_DIR/phase2_build.log"
        sw_args=(--out "$SUITE_DIR/search_modern" --bench build/bench --core "$CORE" --resume)
        [[ $QUICK == 1 ]] && sw_args+=(--quick)
        if python3 scripts/modern_heatmap_sweep.py "${sw_args[@]}" 2>&1 | tee -a "$SUITE_LOG"; then
            if python3 scripts/verify_modern_suite.py "$SUITE_DIR" --quick "$QUICK" --step "phase2_modern_sweep" \
                    >> "$SUITE_LOG" 2>&1; then
                mark_done "phase2_modern_sweep"
            else
                mlog "ERROR: phase2_modern_sweep failed step verification"
                echo "phase2_modern_sweep (verify_failed)" >> "$FAIL_FILE"
            fi
        else
            rc=$?
            mlog "ERROR: phase2_modern_sweep failed with rc=$rc"
            echo "phase2_modern_sweep (rc=$rc)" >> "$FAIL_FILE"
        fi
    else
        mlog "phase2_modern_sweep: skipped (RESUME_DIR full-artifact check passed)"
    fi
fi

# ==================== PHASE 3: Fair Multi-Backend Paired Confirmations (exp14..18) ===========
if [[ $SKIP_PHASE3 != 1 ]]; then
    run_exp_step "phase3_exp14_jit_1t" "$SUITE_DIR/phase3_exp14_jit_1t" \
        ./experiments/exp14_jit_1t.sh || true
    run_exp_step "phase3_exp15_jit_ccd" "$SUITE_DIR/phase3_exp15_jit_ccd" \
        ./experiments/exp15_jit_ccd.sh || true
    run_exp_step "phase3_exp16_worksteal" "$SUITE_DIR/phase3_exp16_worksteal" \
        ./experiments/exp16_worksteal.sh || true
    run_exp_step "phase3_exp17_brgemm_splitk" "$SUITE_DIR/phase3_exp17_brgemm_splitk" \
        ./experiments/exp17_brgemm_splitk.sh || true
    run_exp_step "phase3_exp18_prepack_nt" "$SUITE_DIR/phase3_exp18_prepack_nt" \
        ./experiments/exp18_prepack_nt.sh || true
fi

# ==================== PHASE 4: Modern Scaling Curves, PMU Proofs & 21 Heatmaps ===============
if [[ $SKIP_PHASE4 != 1 ]]; then
    run_exp_step "phase4_modern_curves" "$SUITE_DIR/phase4_modern_curves" \
        ./experiments/exp_modern_curves.sh || true
    run_exp_step "phase4_modern_pmu" "$SUITE_DIR/phase4_modern_pmu" \
        ./experiments/exp_modern_pmu.sh || true

    if [[ -s "$SUITE_DIR/search_modern/modern_objectives.csv" ]]; then
        if ! step_done "phase4_modern_heatmaps"; then
            rm -rf "$SUITE_DIR/heatmaps"
            mkdir -p "$SUITE_DIR/heatmaps"
            mlog "Phase 4: rendering all 21 modern heatmaps (.png + .svg) and parameter reports"
            hm_args=(--sweep-dir "$SUITE_DIR/search_modern" --out "$SUITE_DIR/heatmaps")
            [[ $QUICK != 1 ]] && hm_args+=(--strict-complete)
            if python3 scripts/plot_modern_heatmaps.py "${hm_args[@]}" 2>&1 | tee -a "$SUITE_LOG"; then
                if python3 scripts/verify_modern_suite.py "$SUITE_DIR" --quick "$QUICK" --step "phase4_modern_heatmaps" \
                        >> "$SUITE_LOG" 2>&1; then
                    mark_done "phase4_modern_heatmaps"
                else
                    mlog "ERROR: phase4_modern_heatmaps failed full heatmap file check"
                    echo "phase4_modern_heatmaps (verify_failed)" >> "$FAIL_FILE"
                fi
            else
                rc=$?
                mlog "ERROR: phase4_modern_heatmaps failed with rc=$rc"
                echo "phase4_modern_heatmaps (rc=$rc)" >> "$FAIL_FILE"
            fi
        else
            mlog "phase4_modern_heatmaps: skipped (RESUME_DIR full-artifact check passed)"
        fi
    elif [[ $SKIP_PHASE2 != 1 ]]; then
        mlog "ERROR: missing search_modern/modern_objectives.csv for heatmap generation"
        echo "phase4_modern_heatmaps (missing_sweep_csv)" >> "$FAIL_FILE"
    fi
fi

# ==================== STRICT VERIFICATION & MODERN_OVERVIEW.md SYNTHESIS =====================
SKIPPED_LIST=()
[[ $SKIP_PHASE0 == 1 ]] && SKIPPED_LIST+=(0)
[[ $SKIP_PHASE1 == 1 ]] && SKIPPED_LIST+=(1)
[[ $SKIP_PHASE2 == 1 ]] && SKIPPED_LIST+=(2)
[[ $SKIP_PHASE3 == 1 ]] && SKIPPED_LIST+=(3)
[[ $SKIP_PHASE4 == 1 ]] && SKIPPED_LIST+=(4)
SKIP_CSV=$(IFS=,; echo "${SKIPPED_LIST[*]}")

python3 scripts/verify_modern_suite.py "$SUITE_DIR" \
    --quick "$QUICK" --r0 "${R0:-}" --skip-phases "$SKIP_CSV" --write-overview

mlog "run_modern_suite finished cleanly! Overview: $SUITE_DIR/MODERN_OVERVIEW.md"
mlog "Heatmaps (21 .png + .svg pairs): $SUITE_DIR/heatmaps/"
mlog "Remember after formal run to restore power/frequency settings: sudo ./scripts/restore_env.sh"
