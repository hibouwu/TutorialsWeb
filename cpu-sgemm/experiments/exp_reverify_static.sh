#!/usr/bin/env bash
# Same-day Tier 2 ABBA re-verification of locked static baselines (v7..v13)
# against strictly matched OpenBLAS backends (`openblas_avx2`, `Cooperlake` AVX-512, `Zen` MT):
#   1. Single-core (1T):
#      - rev_1t_avx2_openblas_vs_v7 : openblas_avx2 -> avx2_params_tuned (v7)
#      - rev_1t_v8_vs_v9            : avx512_params_tuned (v8) -> avx512_asm (v9)
#      - rev_1t_openblas512_vs_v8   : openblas (Cooperlake) -> avx512_params_tuned (v8)
#   2. Multi-core (8T 4+4 & 16T 8+8):
#      - rev_16t_v10_vs_v11         : omp_ic (v10) -> omp_shared_b (v11)
#      - rev_16t_v11_vs_v12         : omp_shared_b (v11) -> omp_ic_jr (v12)
#      - rev_16t_v12_vs_v13         : omp_ic_jr (v12) -> omp_ccd (v13)
#      - rev_4p4_v12_vs_v13         : omp_ic_jr (v12) -> omp_ccd (v13) on cross-CCD 0-3,8-11
#      - rev_16t_openblas512_vs_v13 : openblas (Cooperlake AVX-512) -> omp_ccd (v13)
#      - rev_16t_openblas_zen_vs_v13: openblas_zen_mt (OPENBLAS_CORETYPE=Zen) -> omp_ccd (v13)
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
CCD_4_4=${CCD_4_4:-0-3,8-11}
CCD_8_8=${CCD_8_8:-0-15}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
LOCKED_MT=${LOCKED_MT:-}
PLAN=0
STRICT_CI=1
BATCH=auto

if [[ -z $LOCKED_MT ]]; then
    LOCKED_MT=$(ls -t "results/$HOST"/tonight_7h/*/search_mt/locked_mt.json \
                      "results/$HOST"/search_mt/*/locked_mt.json 2>/dev/null | head -1 || true)
fi

if [[ $QUICK == 1 ]]; then
    SIZES_1T=${SIZES_1T:-384,1025}
    SIZES_MT=${SIZES_MT:-384,1025}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    BENCH_EXTRA="--warmup 1 --reps 3"
else
    SIZES_1T=${SIZES_1T:-384,511,513,768,1023,1025,1536}
    SIZES_MT=${SIZES_MT:-384,768,1023,1025,1056,1536,2560,3840}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=0; DIAG_REPS=20
    BENCH_EXTRA="--warmup 2 --reps 10"
fi

EXP_VARS=(QUICK CORE CCD_4_4 CCD_8_8 LOCKED_MT SIZES_1T SIZES_MT CONFIDENCE THRESHOLD R0 BLOCKS)
exp_begin exp_reverify_static exp_reverify_static "$@"
exp_require_locked v7 v8 v9 v10 v11 v12 v13
exp_build

taskset -c "$CORE" build/verify --impl avx2_params_tuned,avx512_params_tuned,avx512_asm,openblas_avx2,openblas \
    --threads 1 >> "$OUT/verify.log"
taskset -c "$CCD_8_8" build/verify --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,openblas \
    --threads 16 >> "$OUT/verify.log"

# Build 8T_4p4 topology-locked binary for v12/v13 if locked_mt.json is present
BIN_4P4="build/bench"
if [[ -n $LOCKED_MT && -f $LOCKED_MT ]]; then
    flags_4p4=$(python3 - "$LOCKED_MT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import search as S

data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("locked", {})
flags = []
for v in ("v12", "v13"):
    if v in data and "8T_4p4" in data[v]:
        c = data[v]["8T_4p4"]["cand"]
        mv = v.upper()
        flags.extend(f"-DSGEMM_{mv}_{S.MACRO[k]}={c[k]}" for k in sorted(c))
print(" ".join(flags))
EOF
)
    if [[ -n $flags_4p4 ]]; then
        b4_dir="build/rev-4p4-$$"
        EXP_TMP+=("$b4_dir")
        log "building 8T_4p4 topology-locked binary ($flags_4p4)"
        cmake -S . -B "$b4_dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags_4p4" \
            -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF >> "$OUT/build.log" 2>&1
        cmake --build "$b4_dir" -j --target bench verify >> "$OUT/build.log" 2>&1
        taskset -c "$CCD_4_4" "$b4_dir/verify" --impl omp_ic_jr,omp_ccd --threads 8 >> "$OUT/verify.log"
        BIN_4P4="$b4_dir/bench"
    fi
fi

# 1. Single-core static baseline re-verification
CPUS=$CORE THREADS=1 SIZES=$SIZES_1T paired_compare rev_1t_avx2_openblas_vs_v7 openblas_avx2 avx2_params_tuned
CPUS=$CORE THREADS=1 SIZES=$SIZES_1T paired_compare rev_1t_v8_vs_v9 avx512_params_tuned avx512_asm
CPUS=$CORE THREADS=1 SIZES=$SIZES_1T paired_compare rev_1t_openblas512_vs_v8 openblas avx512_params_tuned

# 2. Multi-core static baseline re-verification
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT paired_compare rev_16t_v10_vs_v11 omp_ic omp_shared_b
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT paired_compare rev_16t_v11_vs_v12 omp_shared_b omp_ic_jr
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT paired_compare rev_16t_v12_vs_v13 omp_ic_jr omp_ccd
BENCH=$BIN_4P4 CPUS=$CCD_4_4 THREADS=8 SIZES=$SIZES_MT paired_compare rev_4p4_v12_vs_v13 omp_ic_jr omp_ccd
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT paired_compare rev_16t_openblas512_vs_v13 openblas omp_ccd
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT paired_compare_zen_mt rev_16t_openblas_zen_vs_v13 omp_ccd -

python3 - "$OUT" <<'EOF'
import csv, sys
from pathlib import Path

out = Path(sys.argv[1])
tags = [
    "rev_1t_avx2_openblas_vs_v7",
    "rev_1t_v8_vs_v9",
    "rev_1t_openblas512_vs_v8",
    "rev_16t_v10_vs_v11",
    "rev_16t_v11_vs_v12",
    "rev_16t_v12_vs_v13",
    "rev_4p4_v12_vs_v13",
    "rev_16t_openblas512_vs_v13",
    "rev_16t_openblas_zen_vs_v13",
]
md = [
    "# 历史静态基线同日重验证汇总（`v7`–`v13` vs 严格同 ISA OpenBLAS 后端）\n",
    "| 对照标签 | `base -> new` | 线程 | 尺寸 `N` | 进程数 | 加速比 `S` | 增益 `g` [95% CI] | 判定 |",
    "| :--- | :--- | ---: | :--- | ---: | ---: | ---: | :--- |",
]
for t in tags:
    for r in csv.DictReader(open(out / t / "ci.csv", newline="", encoding="utf-8")):
        g = float(r["gain"]) * 100.0
        lo = float(r["gain_lo"]) * 100.0
        hi = float(r["gain_hi"]) * 100.0
        md.append(
            f"| `{t}` | `{r['base']} -> {r['new']}` | {r['threads']} | `{r['N']}` | "
            f"{r['processes']} | {float(r['speedup']):.4f}x | `{g:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]` | `{r['verdict']}` |"
        )
(out / "reverify_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
EOF

log "exp_reverify_static completed in $OUT"
