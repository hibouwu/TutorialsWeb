#!/usr/bin/env bash
# Milestone M2 single-core v14 ("jit_1t") comprehensive fair multi-backend confirmation:
#   1. Cold-process initialization micro-calibration + W^X JIT compilation latency (ms);
#   2. Small-matrix SUP direct regime (32,48,64,96,128):
#      - AVX-512: v8 -> jit_1t, v9 -> jit_1t, openblas (Cooperlake) -> jit_1t;
#      - AVX2   : v7 -> jit_1t (avx2), openblas_avx2 (Zen) -> jit_1t (avx2);
#   3. 1T holdout sizes (384,511,513,768,1023,1025,1536):
#      - AVX-512: v8 -> jit_1t, v9 -> jit_1t, openblas -> jit_1t;
#      - Auto   : openblas -> jit_1t (unpinned SGEMM_JIT_ISA, testing 5% hysteresis guard);
#      - AVX2   : v7 -> jit_1t (avx2), openblas_avx2 -> jit_1t (avx2);
#   4. Skinny rectangular regime (4x2048x256,6x4096x512,8x2048x256,16x4096x512): AVX-512 & AVX2;
#   5. Fused single-pass in-register Epilogue (bias_relu, beta_bias_relu) vs two-pass OpenBLAS (AVX-512 & AVX2).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

CPUS=${CPUS:-${CORE:-2}}
THREADS=1
QUICK=${QUICK:-0}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN=0
STRICT_CI=1

if [[ $QUICK == 1 ]]; then
    COLD_RUNS=${COLD_RUNS:-4}
    SIZES_SUP=${SIZES_SUP:-64,128}
    SIZES_HOLD=${SIZES_HOLD:-384,1025}
    SIZES_SKINNY=${SIZES_SKINNY:-6x2048x256,16x4096x512}
    SIZES_EPI=${SIZES_EPI:-256,16x2048x512}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    BASE_EXTRA="--warmup 1 --reps 3"
else
    COLD_RUNS=${COLD_RUNS:-20}
    SIZES_SUP=${SIZES_SUP:-32,48,64,96,128}
    SIZES_HOLD=${SIZES_HOLD:-384,511,513,768,1023,1025,1536}
    SIZES_SKINNY=${SIZES_SKINNY:-4x2048x256,6x4096x512,8x2048x256,16x4096x512}
    SIZES_EPI=${SIZES_EPI:-256,512,1024,16x4096x512}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=1; DIAG_REPS=30
    BASE_EXTRA="--warmup 2 --reps 10"
fi
BATCH=auto

EXP_VARS=(CPUS QUICK COLD_RUNS SIZES_SUP SIZES_HOLD SIZES_SKINNY SIZES_EPI CONFIDENCE THRESHOLD R0 BLOCKS)
exp_begin exp14_jit_1t exp14_jit_1t "$@"
exp_require_locked v7 v8 v9
exp_build

log "verifying jit_1t, v7, v8, v9, openblas, openblas_avx2 (AVX-512, Auto & AVX2)"
taskset -c "$CPUS" build/verify --impl avx2_params_tuned,avx512_params_tuned,avx512_asm,jit_1t,openblas,openblas_avx2 \
    --threads 1 >> "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CPUS" build/verify --impl jit_1t --threads 1 >> "$OUT/verify.log"

# 1. Cold-process solver + W^X JIT startup latency measurement (AB/BA order-balanced, unclipped)
python3 - "$CPUS" "$COLD_RUNS" "$OUT/cold_init.json" <<'EOF'
import json, statistics, subprocess, sys, time

cpu, runs, out_json = sys.argv[1], int(sys.argv[2]), sys.argv[3]
jit_ms, nop_ms, diffs_ms = [], [], []

def run_one(impl_name):
    t0 = time.perf_counter_ns()
    subprocess.run(["taskset", "-c", cpu, "build/bench", "--impl", impl_name, "--sizes", "4",
                    "--warmup", "0", "--reps", "1", "--batch", "1", "--pmu", "off"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return (time.perf_counter_ns() - t0) / 1e6

for idx in range(runs):
    if idx % 2 == 0:
        t_nop = run_one("naive")
        t_jit = run_one("jit_1t")
    else:
        t_jit = run_one("jit_1t")
        t_nop = run_one("naive")
    nop_ms.append(t_nop)
    jit_ms.append(t_jit)
    diffs_ms.append(t_jit - t_nop)

med_diff = statistics.median(diffs_ms)
res = {
    "runs": runs,
    "order": "alternating_AB_BA",
    "median_proc_jit_ms": round(statistics.median(jit_ms), 3),
    "median_proc_baseline_ms": round(statistics.median(nop_ms), 3),
    "paired_median_net_jit_init_ms": round(med_diff, 3),
    "paired_mean_net_jit_init_ms": round(statistics.fmean(diffs_ms), 3),
}
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(res, f, indent=2)
print(f"cold init latency: {res}")
EOF

# 2. Small-matrix SUP direct regime (AVX-512 & strict AVX2)
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SUP DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare sup_v8_vs_v14 avx512_params_tuned jit_1t
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SUP DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare sup_v9_vs_v14 avx512_asm jit_1t
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SUP DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare sup_openblas_vs_v14 openblas jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_SUP DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare sup_avx2_v7_vs_v14 avx2_params_tuned jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_SUP DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare sup_avx2_openblas_vs_v14 openblas_avx2 jit_1t

# 3. 1T holdout regime (AVX-512, Auto-ISA hysteresis check, and strict AVX2)
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_HOLD BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_v8_vs_v14 avx512_params_tuned jit_1t
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_HOLD BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_v9_vs_v14 avx512_asm jit_1t
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_HOLD BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_openblas_vs_v14 openblas jit_1t
unset SGEMM_JIT_ISA SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN || true
SIZES=$SIZES_HOLD DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_auto_openblas_vs_v14 openblas jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_HOLD DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_avx2_v7_vs_v14 avx2_params_tuned jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_HOLD BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare hold_avx2_openblas_vs_v14 openblas_avx2 jit_1t

# 4. Skinny rectangular regime (AVX-512 & strict AVX2)
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SKINNY DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare skinny_openblas_vs_v14 openblas jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_SKINNY DIAG=0 BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare skinny_avx2_openblas_vs_v14 openblas_avx2 jit_1t

# 5. Single-pass in-register Epilogue fusion vs two-pass OpenBLAS + SIMD (AVX-512 & AVX2)
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_EPI DIAG=0 BENCH_EXTRA="$BASE_EXTRA --epilogue bias_relu" \
    paired_compare epilogue_bias_relu openblas jit_1t
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_EPI DIAG=0 BENCH_EXTRA="$BASE_EXTRA --epilogue beta_bias_relu" \
    paired_compare epilogue_beta_bias_relu openblas jit_1t
SGEMM_JIT_ISA=avx2 SIZES=$SIZES_EPI DIAG=0 BENCH_EXTRA="$BASE_EXTRA --epilogue bias_relu" \
    paired_compare epilogue_avx2_bias_relu openblas_avx2 jit_1t

log "exp14_jit_1t completed in $OUT"
