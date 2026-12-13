#!/usr/bin/env bash
# Modern PMU hardware counter proof (`v7` vs `v14 AVX2`, `v8` vs `v14 AVX-512`) across SUP & Large N:
#   Profiles G1 (IPC & useful FLOP/cyc), G2 (Top-Down retiring/backend), G3 (load/SQ stalls),
#   G4 (FP scheduler & ROB stalls), and G8 (L1/L2 DTLB & HW/SW prefetches) on {64, 128, 1024, 2048}.
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
PMU_GROUPS=${PMU_GROUPS:-G1,G2,G3,G4,G8}

if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-64,256}
    BENCH_ARGS=${BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 0.4}
else
    SIZES=${SIZES:-64,128,1024,2048}
    BENCH_ARGS=${BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 3}
fi

EXP_VARS=(QUICK CORE SIZES PMU_GROUPS BENCH_ARGS)
exp_begin exp_modern_pmu exp_modern_pmu "$@"
exp_require_locked v7 v8
exp_build

run_pmu() {
    local tag=$1 impl=$2 isa=$3
    local -a env_cmd=()
    [[ $isa != "-" ]] && env_cmd=(env "SGEMM_JIT_ISA=$isa")
    log "profiling $tag ($impl, isa=$isa) on sizes=$SIZES groups=$PMU_GROUPS"
    "${env_cmd[@]}" python3 scripts/profile.py "$impl" --label "$tag" --out "$OUT/$tag" \
        --core "$CORE" --sizes "$SIZES" --groups "$PMU_GROUPS" --bench-args "$BENCH_ARGS"
}

run_pmu "v8_avx512_static" "avx512_params_tuned" "-"
run_pmu "v14_avx512_jit"   "jit_1t"              "avx512"
run_pmu "v7_avx2_static"   "avx2_params_tuned"   "-"
run_pmu "v14_avx2_jit"     "jit_1t"              "avx2"

python3 - "$OUT" "$SIZES" <<'EOF'
import csv, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
sizes = [s for s in sys.argv[2].split(",") if s]
targets = ["v8_avx512_static", "v14_avx512_jit", "v7_avx2_static", "v14_avx2_jit"]
key_metrics = [
    "flop_cyc", "peak", "ipc", "retiring", "backend",
    "mem_share", "sq_full", "fpsch_full", "dtlb1", "dtlb2",
]

loaded = {}
cov_map = {}
for t in targets:
    for r in csv.DictReader(open(out / t / "metrics.csv", newline="", encoding="utf-8")):
        loaded[(t, r["metric"])] = r
    by_n = {}
    for r in csv.DictReader(open(out / t / "coverage.csv", newline="", encoding="utf-8")):
        by_n.setdefault(r["N"], []).append(100.0 * float(r["timed_s"]) / float(r["elapsed_s"]))
    for n, vs in by_n.items():
        cov_map[(t, n)] = f"{statistics.fmean(vs):.1f}"

csv_rows = []
md = [
    "# 现代 JIT (`v14`) vs 静态调优内核 (`v7`, `v8`) PMU 硬件计数器对照\n",
    "| 指标 | 单位 | 尺寸 `N` | `v8` (AVX-512 静态) | `v14` (AVX-512 JIT) | `v7` (AVX2 静态) | `v14` (AVX2 JIT) |",
    "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
]
for m in key_metrics:
    sample = loaded.get((targets[0], m))
    if not sample:
        continue
    label_txt = sample["label"]
    unit = sample["unit"]
    for n in sizes:
        col = f"N{n}"
        vals = [loaded[(t, m)][col] for t in targets]
        csv_rows.append([m, label_txt, unit, n, *vals])
        md.append(f"| {label_txt} | {unit} | `{n}` | {vals[0]} | **{vals[1]}** | {vals[2]} | **{vals[3]}** |")

for n in sizes:
    cvals = [cov_map.get((t, n), "") for t in targets]
    csv_rows.append(["coverage", "计时覆盖率（timed_s / elapsed_s）", "%", n, *cvals])
    md.append(f"| 计时覆盖率（`timed_s / elapsed_s`） | % | `{n}` | {cvals[0]} | {cvals[1]} | {cvals[2]} | {cvals[3]} |")

with open(out / "pmu_comparison.csv", "w", newline="", encoding="utf-8") as cf:
    w = csv.writer(cf)
    w.writerow(["metric", "label", "unit", "N", *targets])
    w.writerows(csv_rows)
(out / "pmu_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
EOF

log "exp_modern_pmu completed in $OUT"
