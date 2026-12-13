#!/usr/bin/env bash
# Milestone M5b Pre-packed B + Beyond-L3 Serpentine + 4-Gate vmovntps v18 ("omp_prepack_nt"):
#   1. Static-weight inference pre-packing (`omp_prepack_nt+prepack:v18_prepack`) at 16T:
#      - prepack_online_vs_prepacked : omp_prepack_nt -> v18_prepack (pure online-pack elimination)
#      - prepack_v17_vs_v18          : omp_brgemm_splitk -> v18_prepack
#      - prepack_openblas_vs_v18     : openblas (Cooperlake AVX-512) -> v18_prepack
#      - prepack_openblas_zen_vs_v18 : openblas_zen_mt (OPENBLAS_CORETYPE=Zen) -> v18_prepack
#   2. Beyond-64MiB L3 large-matrix single-variable ablation (N in {3840, 4096, 5120, 6144}) at 16T:
#      - large_v17_vs_v18_snake      : omp_brgemm_splitk -> omp_prepack_nt+nont:v18_snake
#      - large_v18_snake_vs_nt       : omp_prepack_nt+nont:v18_snake -> omp_prepack_nt:v18_snake_nt
#      - large_v18_beta1_gate_ctrl   : +nont vs default under --epilogue beta1 (alpha=1, beta=1 Gate-2 negative control!)
#      - large_openblas_vs_v18       : openblas (Cooperlake AVX-512) -> omp_prepack_nt
#      - large_openblas_zen_vs_v18   : openblas_zen_mt (Zen MT) -> omp_prepack_nt (AVX-512)
#      - large_avx2_zen_vs_v18       : openblas_zen_mt (Zen MT) -> omp_prepack_nt (AVX2, strict AVX2-vs-AVX2)
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CPUS=${CPUS:-0-15}
THREADS=${THREADS:-16}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN=0
STRICT_CI=1

if [[ $QUICK == 1 ]]; then
    SIZES_PREPACK=${SIZES_PREPACK:-16x2048x4096,512,1024}
    SIZES_LARGE=${SIZES_LARGE:-3840,4096}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    BASE_EXTRA="--warmup 1 --reps 2"
else
    SIZES_PREPACK=${SIZES_PREPACK:-8x4096x4096,16x4096x8192,32x4096x4096,512,1024,2048}
    SIZES_LARGE=${SIZES_LARGE:-3840,4096,5120,6144}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=0; DIAG_REPS=10
    BASE_EXTRA="--warmup 2 --reps 6"
fi
BATCH=auto

EXP_VARS=(QUICK CPUS THREADS SIZES_PREPACK SIZES_LARGE CONFIDENCE THRESHOLD R0 BLOCKS)
exp_begin exp18_prepack_nt exp18_prepack_nt "$@"
exp_build

taskset -c "$CPUS" build/verify --impl omp_brgemm_splitk,omp_prepack_nt,openblas --threads "$THREADS" >> "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CPUS" build/verify --impl omp_prepack_nt --threads "$THREADS" >> "$OUT/verify.log"
SGEMM_NT_THRESHOLD_BYTES=4096 taskset -c "$CPUS" build/verify --impl omp_prepack_nt --sizes 64,65,256,512 --threads "$THREADS" >> "$OUT/verify.log"

# 1. Static weight pre-packed B evaluation
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_PREPACK BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare prepack_online_vs_prepacked omp_prepack_nt omp_prepack_nt+prepack:v18_prepack
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_PREPACK BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare prepack_v17_vs_v18 omp_brgemm_splitk omp_prepack_nt+prepack:v18_prepack
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_PREPACK BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare prepack_openblas_vs_v18 openblas omp_prepack_nt+prepack:v18_prepack
SIZES=$SIZES_PREPACK BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare_zen_mt prepack_openblas_zen_vs_v18 omp_prepack_nt+prepack:v18_prepack avx512

# 2. Beyond-64MiB L3 large-matrix single-variable ablation & multi-backend confirmations
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare large_v17_vs_v18_snake omp_brgemm_splitk omp_prepack_nt+nont:v18_snake
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare large_v18_snake_vs_nt omp_prepack_nt+nont:v18_snake omp_prepack_nt:v18_snake_nt
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA --epilogue beta1" \
    paired_compare large_v18_beta1_gate_ctrl omp_prepack_nt+nont:v18_beta1_nont omp_prepack_nt:v18_beta1_nt
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare large_openblas_vs_v18 openblas omp_prepack_nt
SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare_zen_mt large_openblas_zen_vs_v18 omp_prepack_nt avx512
SIZES=$SIZES_LARGE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare_zen_mt large_avx2_zen_vs_v18 omp_prepack_nt avx2

python3 - "$OUT" <<'EOF'
import csv, json, sys
from pathlib import Path

out = Path(sys.argv[1])

# Verify Gate-2 beta=1 negative control issued ZERO NT streaming calls while beta=0 issued >0 NT calls
for mp in sorted((out / "large_v18_beta1_gate_ctrl").glob("meta-*.json")):
    m = json.load(open(mp, encoding="utf-8"))
    if m.get("epilogue") != "beta1" or m.get("epilogue_alpha") != 1 or m.get("epilogue_beta") != 1:
        sys.exit(f"{mp}: expected epilogue=beta1 (alpha=1,beta=1), got {m.get('epilogue')} ({m.get('epilogue_alpha')},{m.get('epilogue_beta')})")
    if int(m.get("v18_nt_calls", -1)) != 0:
        sys.exit(f"{mp}: Gate-2 violation — beta=1 run issued {m.get('v18_nt_calls')} NT calls (expected 0)")

for mp in sorted((out / "large_v18_snake_vs_nt").glob("meta-*.json")):
    m = json.load(open(mp, encoding="utf-8"))
    if int(m.get("v18_nt_calls", 0)) <= 0:
        sys.exit(f"{mp}: expected >0 NT streaming calls in large_v18_snake_vs_nt, got {m.get('v18_nt_calls')}")
tags = [
    "prepack_online_vs_prepacked",
    "prepack_v17_vs_v18",
    "prepack_openblas_vs_v18",
    "prepack_openblas_zen_vs_v18",
    "large_v17_vs_v18_snake",
    "large_v18_snake_vs_nt",
    "large_v18_beta1_gate_ctrl",
    "large_openblas_vs_v18",
    "large_openblas_zen_vs_v18",
    "large_avx2_zen_vs_v18",
]
md = [
    "# 实验 18：权重预打包与超 L3 流式写回（`vmovntps` 四重门控）多后端汇总\n",
    "| 对照标签 | `base -> new` | 形状/尺寸 | 加速比 `S` | 增益 `g` [95% CI] | 判定 |",
    "| :--- | :--- | :--- | ---: | ---: | :--- |",
]
for t in tags:
    for r in csv.DictReader(open(out / t / "ci.csv", newline="", encoding="utf-8")):
        g = float(r["gain"]) * 100.0
        lo = float(r["gain_lo"]) * 100.0
        hi = float(r["gain_hi"]) * 100.0
        md.append(
            f"| `{t}` | `{r['base']} -> {r['new']}` | `{r['N']}` | {float(r['speedup']):.4f}x | "
            f"`{g:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]` | `{r['verdict']}` |"
        )
(out / "exp18_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
EOF

log "exp18_prepack_nt completed in $OUT"
