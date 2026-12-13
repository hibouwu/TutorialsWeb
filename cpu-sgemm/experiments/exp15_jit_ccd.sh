#!/usr/bin/env bash
# Milestone M3 multi-core model falsification probes & v15 ("omp_jit_ccd") confirmation:
#   1. Multi-core compile-time model boundary probes:
#      - Register tile 4x32 vs 8x32;
#      - Shared-L3 depth KC in {256, 384, 512};
#      - Fine row granularity MC in {8, 16, 24, 32};
#   2. Tier 2 ABBA & Zen-MT paired confirmations across 8+0, 4+4, and 16T:
#      - small_16t_v13_vs_v15          : N={64,128} (N=64 1T-SUP guard + N=128 16T parallel)
#      - mt_{8p0,4p4,16t}_v13_vs_v15   : static CCD v13 -> dynamic L3-aware JIT v15
#      - mt_16t_v12_vs_v15             : global shared-B v12 -> dynamic JIT v15 (incl. odd N=1025)
#      - mt_16t_openblas_vs_v15        : Cooperlake AVX-512 OpenBLAS -> v15 (AVX-512)
#      - mt_16t_openblas_zen_vs_v15    : OPENBLAS_CORETYPE=Zen MT -> v15 (AVX-512, best-of-OpenBLAS)
#      - mt_16t_avx2_zen_vs_v15        : OPENBLAS_CORETYPE=Zen MT -> v15 (AVX2, strict AVX2-vs-AVX2)
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CCD_8_0=${CCD_8_0:-0-7}
CCD_4_4=${CCD_4_4:-0-3,8-11}
CCD_8_8=${CCD_8_8:-0-15}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN=0
STRICT_CI=1

if [[ $QUICK == 1 ]]; then
    PROBE_SIZES=${PROBE_SIZES:-768,1536}
    SIZES_SMALL=${SIZES_SMALL:-64,128}
    SIZES_MT=${SIZES_MT:-384,1025}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    BENCH_EXTRA="--warmup 1 --reps 3"
else
    PROBE_SIZES=${PROBE_SIZES:-768,1536,2560}
    SIZES_SMALL=${SIZES_SMALL:-64,128}
    SIZES_MT=${SIZES_MT:-384,768,1023,1025,1056,1536,2560,3840}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=1; DIAG_REPS=30
    BENCH_EXTRA="--warmup 2 --reps 10"
fi
BATCH=auto

EXP_VARS=(QUICK CCD_8_0 CCD_4_4 CCD_8_8 PROBE_SIZES SIZES_SMALL SIZES_MT CONFIDENCE THRESHOLD R0 BLOCKS)
exp_begin exp15_jit_ccd exp15_jit_ccd "$@"
exp_require_locked v12 v13
exp_build

taskset -c "$CCD_8_8" build/verify --impl omp_ic_jr,omp_ccd,omp_jit_ccd,openblas --threads 16 >> "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CCD_8_8" build/verify --impl omp_jit_ccd --threads 16 >> "$OUT/verify.log"

# Part 1: Multi-core model falsification grid (4x32, KC in {256,384,512}, MC in {8,16,24,32})
mkdir -p "$OUT/probes"
PROBES=(
    "mr4_mc16_kc256:-DSGEMM_V15_MR=4 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=16 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=256"
    "mr8_mc8_kc256:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=8 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=256"
    "mr8_mc16_kc256:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=16 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=256"
    "mr8_mc24_kc256:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=24 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=256"
    "mr8_mc32_kc256:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=32 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=256"
    "mr8_mc16_kc384:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=16 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=384"
    "mr8_mc16_kc512:-DSGEMM_V15_MR=8 -DSGEMM_V15_NR=32 -DSGEMM_V15_MC=16 -DSGEMM_V15_NC=1536 -DSGEMM_V15_KC=512"
)

for item in "${PROBES[@]}"; do
    ptag=${item%%:*}
    pdefs=${item#*:}
    pdir="build/p15-${ptag}-$$"
    EXP_TMP+=("$pdir")
    log "building model probe $ptag ($pdefs)"
    if ! { cmake -S . -B "$pdir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
                 -DSGEMM_TUNE_SRC=src/v15_jit_ccd.c -DSGEMM_TUNE_DEFS="$pdefs" &&
           cmake --build "$pdir" -j --target bench verify; } >> "$OUT/probes/build.log" 2>&1; then
        tail -30 "$OUT/probes/build.log"
        exit 1
    fi
    SGEMM_JIT_ISA=avx512 taskset -c "$CCD_8_8" "$pdir/verify" --impl omp_jit_ccd --sizes 65,513 --threads 16 >> "$OUT/verify.log"
    for topo in "8p0:$CCD_8_0:8" "4p4:$CCD_4_4:8" "16t:$CCD_8_8:16"; do
        IFS=: read -r tname tcpus tthr <<< "$topo"
        pmeta="$OUT/probes/${ptag}_${tname}-meta.json"
        # shellcheck disable=SC2086
        SGEMM_JIT_ISA=avx512 taskset -c "$tcpus" "$pdir/bench" --impl "omp_jit_ccd:${ptag}_${tname}" --design rounds \
            --blocks "$BLOCKS" --sizes "$PROBE_SIZES" --threads "$tthr" ${BENCH_EXTRA:-} \
            --meta "$pmeta" --csv "$OUT/probes/summary.csv" > "$OUT/probes/${ptag}_${tname}.txt"
        python3 - "$pmeta" "${ptag}_${tname}" "$pdefs" <<'EOF'
import json, re, sys
meta, lab, defs = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2], sys.argv[3]
kv = {m.group(1): int(m.group(2)) for m in re.finditer(r"-DSGEMM_V15_([A-Z]+)=(\d+)", defs)}
want = f"jit-avx512-probe {kv['MR']}x{kv['NR']}/{kv['MC']}x{kv['NC']}x{kv['KC']}"
p = {c["label"]: c.get("params", "") for c in meta["candidates"]}.get(lab, "")
if p != want:
    sys.exit(f"exp15 probe {lab} params mismatch: expected {want!r}, got {p!r}")
EOF
    done
done

# Part 2: Tier 2 ABBA & Zen-MT paired confirmations
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_SMALL DIAG=0 \
    paired_compare small_16t_v13_vs_v15 omp_ccd omp_jit_ccd
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_0 THREADS=8 SIZES=$SIZES_MT DIAG=0 \
    paired_compare mt_8p0_v13_vs_v15 omp_ccd omp_jit_ccd
SGEMM_JIT_ISA=avx512 CPUS=$CCD_4_4 THREADS=8 SIZES=$SIZES_MT DIAG=0 \
    paired_compare mt_4p4_v13_vs_v15 omp_ccd omp_jit_ccd
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT \
    paired_compare mt_16t_v13_vs_v15 omp_ccd omp_jit_ccd
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare mt_16t_v12_vs_v15 omp_ic_jr omp_jit_ccd
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare mt_16t_openblas_vs_v15 openblas omp_jit_ccd
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare_zen_mt mt_16t_openblas_zen_vs_v15 omp_jit_ccd avx512
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare_zen_mt mt_16t_avx2_zen_vs_v15 omp_jit_ccd avx2

log "exp15_jit_ccd completed in $OUT"
