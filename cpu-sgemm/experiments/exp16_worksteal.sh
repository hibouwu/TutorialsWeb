#!/usr/bin/env bash
# Milestone M4 barrier-free lock-free work-stealing v16 ("omp_worksteal") confirmation:
#   1. Homogeneous Tier 2 ABBA & Zen-MT:
#      - 8+0, 4+4, 16T: omp_jit_ccd (v15) -> omp_worksteal (v16);
#      - 16T vs OpenBLAS Cooperlake (AVX-512), OpenBLAS Zen MT (best-of-OpenBLAS),
#        and strict AVX2-vs-AVX2 (SGEMM_JIT_ISA=avx2 vs OpenBLAS Zen MT);
#   2. Asymmetric cross-CCD 8+2 10-core topology (CPU 0-7,8-9):
#      - omp_jit_ccd -> omp_worksteal, Cooperlake -> omp_worksteal, Zen MT -> omp_worksteal;
#   3. Single-core background disturbance resilience (pinned spinner on cpu7 inside 0-15):
#      - omp_jit_ccd -> omp_worksteal & Zen MT -> omp_worksteal with K=1 tail latency (p50/p95/p99).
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
CCD_8_2=${CCD_8_2:-0-7,8-9}
DISTURB_CPU=${DISTURB_CPU:-7}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN=0
STRICT_CI=1

if [[ $QUICK == 1 ]]; then
    SIZES_MT=${SIZES_MT:-384,1025}
    SIZES_ASYM=${SIZES_ASYM:-384,1536}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG_REPS=10
    BENCH_EXTRA="--warmup 1 --reps 3"
else
    SIZES_MT=${SIZES_MT:-384,768,1023,1025,1056,1536,2560,3840}
    SIZES_ASYM=${SIZES_ASYM:-384,768,1025,1536,2560}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG_REPS=60
    BENCH_EXTRA="--warmup 2 --reps 10"
fi
BATCH=auto

EXP_VARS=(QUICK CCD_8_0 CCD_4_4 CCD_8_8 CCD_8_2 DISTURB_CPU SIZES_MT SIZES_ASYM CONFIDENCE THRESHOLD R0 BLOCKS DIAG_REPS)
exp_begin exp16_worksteal exp16_worksteal "$@"
exp_build

taskset -c "$CCD_8_8" build/verify --impl omp_jit_ccd,omp_worksteal,openblas --threads 16 >> "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CCD_8_8" build/verify --impl omp_worksteal --threads 16 >> "$OUT/verify.log"
taskset -c "$CCD_8_2" build/verify --impl omp_jit_ccd,omp_worksteal --threads 10 --sizes 65,193,513 >> "$OUT/verify.log"

# 1. Homogeneous topologies (8+0, 4+4, 16T)
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_0 THREADS=8 SIZES=$SIZES_MT DIAG=0 \
    paired_compare homo_8p0_v15_vs_v16 omp_jit_ccd omp_worksteal
SGEMM_JIT_ISA=avx512 CPUS=$CCD_4_4 THREADS=8 SIZES=$SIZES_MT DIAG=0 \
    paired_compare homo_4p4_v15_vs_v16 omp_jit_ccd omp_worksteal
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=1 \
    paired_compare homo_16t_v15_vs_v16 omp_jit_ccd omp_worksteal
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare homo_16t_openblas_vs_v16 openblas omp_worksteal
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare_zen_mt homo_16t_openblas_zen_vs_v16 omp_worksteal avx512
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_MT DIAG=0 \
    paired_compare_zen_mt homo_16t_avx2_zen_vs_v16 omp_worksteal avx2

# 2. Asymmetric 8+2 10-core cross-CCD topology
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_2 THREADS=10 SIZES=$SIZES_ASYM DIAG=1 \
    paired_compare asym_8p2_v15_vs_v16 omp_jit_ccd omp_worksteal
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_2 THREADS=10 SIZES=$SIZES_ASYM DIAG=0 \
    paired_compare asym_8p2_openblas_vs_v16 openblas omp_worksteal
CPUS=$CCD_8_2 THREADS=10 SIZES=$SIZES_ASYM DIAG=0 \
    paired_compare_zen_mt asym_8p2_openblas_zen_vs_v16 omp_worksteal avx512

# 3. Single-core background disturbance resilience (pinned spinner on DISTURB_CPU inside CCD_8_8)
python3 - "$CCD_8_8" "$DISTURB_CPU" <<'EOF'
import sys

def expand_cpulist(spec):
    cpus = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus

team = expand_cpulist(sys.argv[1])
disturb = expand_cpulist(sys.argv[2])
if not disturb or not disturb <= team:
    sys.exit(f"DISTURB_CPU={sys.argv[2]!r} must be a subset of team CPUs CCD_8_8={sys.argv[1]!r}")
EOF

SPINNER_PID=""
cleanup_spinner() {
    if [[ -n ${SPINNER_PID:-} ]] && kill -0 "$SPINNER_PID" 2>/dev/null; then
        kill "$SPINNER_PID" 2>/dev/null || true
        wait "$SPINNER_PID" 2>/dev/null || true
    fi
}
on_exit_exp16() {
    local rc=$?
    trap - EXIT
    cleanup_spinner
    exp_end "$rc" || true
    exit "$rc"
}
trap on_exit_exp16 EXIT

log "starting controlled background CPU spinner on cpu${DISTURB_CPU} for straggler test"
taskset -c "$DISTURB_CPU" python3 -c "
x = 1
while True:
    x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
" &
SPINNER_PID=$!
sleep 0.1
if ! kill -0 "$SPINNER_PID" 2>/dev/null; then
    echo "error: background spinner on cpu${DISTURB_CPU} exited prematurely" >&2
    exit 1
fi

SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_ASYM DIAG=1 \
    paired_compare disturbed_16t_v15_vs_v16 omp_jit_ccd omp_worksteal
if ! kill -0 "$SPINNER_PID" 2>/dev/null; then
    echo "error: background spinner on cpu${DISTURB_CPU} died during disturbed_16t_v15_vs_v16" >&2
    exit 1
fi

CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_ASYM DIAG=1 \
    paired_compare_zen_mt disturbed_16t_openblas_zen_vs_v16 omp_worksteal avx512
if ! kill -0 "$SPINNER_PID" 2>/dev/null; then
    echo "error: background spinner on cpu${DISTURB_CPU} died during disturbed_16t_openblas_zen_vs_v16" >&2
    exit 1
fi

cleanup_spinner
SPINNER_PID=""

# 4. Extract K=1 single-call p50 / p95 / p99 tail latency report
python3 - "$OUT" <<'EOF'
import csv, math, sys
from collections import defaultdict
from pathlib import Path

out = Path(sys.argv[1])

def quantile(sorted_v, q):
    if not sorted_v:
        return math.nan
    h = (len(sorted_v) - 1) * q
    lo = int(h)
    if lo + 1 >= len(sorted_v):
        return sorted_v[-1]
    return sorted_v[lo] + (h - lo) * (sorted_v[lo + 1] - sorted_v[lo])

def collect_k1(raw_csv):
    by_lab_n = defaultdict(list)
    for r in csv.DictReader(open(raw_csv, newline="", encoding="utf-8")):
        ms = (float(r["wall_ns"]) / max(1, int(r["K"]))) / 1e6
        by_lab_n[(r["label"], r["N"])].append(ms)
    return by_lab_n

specs = [
    ("homo_16t_v15_vs_v16", "k1-raw.csv", None, "omp_jit_ccd", "omp_worksteal"),
    ("asym_8p2_v15_vs_v16", "k1-raw.csv", None, "omp_jit_ccd", "omp_worksteal"),
    ("disturbed_16t_v15_vs_v16", "k1-raw.csv", None, "omp_jit_ccd", "omp_worksteal"),
    ("disturbed_16t_openblas_zen_vs_v16", "k1-zen-raw.csv", "k1-new-raw.csv", "openblas_zen_mt", "omp_worksteal"),
]

csv_rows = []
md = [
    "# 实验 16：无屏障工作窃取 `K=1` 单次调用延迟分位数（`p50 / p95 / p99`）汇总\n",
    "> 注：每组 `K=1` 诊断流为单独立进程（`1p`）内的单次调用采样（列中注明每格有效调用样本数 `n`）。\n",
    "| 场景 | 尺寸 `N` | 样本数 | 基线 (`p50 / p95 / p99` ms, `p99/p50`) | `v16` (`p50 / p95 / p99` ms, `p99/p50`) | `p99` 尾延迟缩减比 |",
    "| :--- | :--- | ---: | ---: | ---: | ---: |",
]
for tag, f1, f2, base_l, new_l in specs:
    d1 = collect_k1(out / tag / f1)
    d2 = collect_k1(out / tag / f2) if f2 else d1
    sizes = sorted({n for (_, n) in d1}, key=lambda x: int(x) if x.isdigit() else 0)
    for n in sizes:
        vb = sorted(d1[(base_l, n)])
        vn = sorted(d2[(new_l, n)])
        if not vb or not vn:
            sys.exit(f"exp16 tail summary missing k1 samples for {tag} N={n}")
        b50, b95, b99 = quantile(vb, 0.5), quantile(vb, 0.95), quantile(vb, 0.99)
        n50, n95, n99 = quantile(vn, 0.5), quantile(vn, 0.95), quantile(vn, 0.99)
        red = b99 / n99 if n99 > 0 else math.nan
        samp_note = f"1p/{len(vb)}c" if len(vb) == len(vn) else f"1p/{len(vb)}:{len(vn)}c"
        csv_rows.append([
            tag, n, len(vb), base_l, f"{b50:.4f}", f"{b95:.4f}", f"{b99:.4f}", f"{b99/b50:.3f}",
            new_l, f"{n50:.4f}", f"{n95:.4f}", f"{n99:.4f}", f"{n99/n50:.3f}", f"{red:.4f}",
        ])
        md.append(
            f"| `{tag}` | `{n}` | `{samp_note}` | `{base_l}`: {b50:.3f} / {b95:.3f} / {b99:.3f} (`{b99/b50:.2f}x`) | "
            f"`{new_l}`: **{n50:.3f} / {n95:.3f} / {n99:.3f}** (`{n99/n50:.2f}x`) | **{red:.2f}x** |"
        )

with open(out / "exp16_tail_summary.csv", "w", newline="", encoding="utf-8") as cf:
    w = csv.writer(cf)
    w.writerow(["scenario", "N", "samples_1p", "base", "base_p50_ms", "base_p95_ms", "base_p99_ms", "base_p99_p50",
                "new", "new_p50_ms", "new_p95_ms", "new_p99_ms", "new_p99_p50", "p99_reduction_x"])
    w.writerows(csv_rows)
(out / "exp16_tail_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
EOF

log "exp16_worksteal completed in $OUT"
