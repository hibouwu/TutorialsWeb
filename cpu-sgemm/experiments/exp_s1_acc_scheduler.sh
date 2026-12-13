#!/usr/bin/env bash
# Single-core ablation S1 (docs/BLOCKING_MODEL.md §3.3 & docs/MODERN_JIT_AND_MT_PLAN.md §4.1):
#   Hold v8 ("avx512_params_tuned") at fixed common macro-blocking MC=96, NC=1536, KC=256
#   (96 is divisible by 4, 6, 8, 12) and identical switches (pfa=0, pfb=0, pka=0, pkb=0, pfc=0,
#   fence=1) across tail-free sizes N in {768, 1536}, varying only MR in {4, 6, 8, 12}
#   (corresponding to 8, 12, 16, 24 active ZMM accumulators, co-varying with 1/MR B_r load density).
#
# Usage:
#   scripts/measure.sh ./experiments/exp_s1_acc_scheduler.sh
#   QUICK=1 FORCE=1 ./experiments/exp_s1_acc_scheduler.sh   # informal smoke test
#
# Output: results/<host>/s1_acc_scheduler/<stamp>/ (s1_summary.md, s1_summary.csv, timing/, profile_*/)
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

CORE=${CORE:-2}
QUICK=${QUICK:-0}
MRS=${MRS:-4,6,8,12}
NR=32
MC=${MC:-96}
NC=${NC:-1536}
KC=${KC:-256}
# Note: never name this variable GROUPS (Bash built-in read-only/dynamic supplementary GID array).
PMU_GROUPS=${PMU_GROUPS:-G1,G2,G3,G4}
ALLOW_TAILS=${ALLOW_TAILS:-0}

if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-768}
    PROCESSES=${PROCESSES:-2}
    BLOCKS=${BLOCKS:-1}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 0.5}
else
    SIZES=${SIZES:-768,1536}
    PROCESSES=${PROCESSES:-8}
    BLOCKS=${BLOCKS:-4}
    BENCH_EXTRA=${BENCH_EXTRA:-}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 5}
fi

# Validate PMU_GROUPS and tail-free divisibility invariants up front before building anything.
python3 - "$PMU_GROUPS" "$SIZES" "$MRS" "$NR" "$MC" "$NC" "$KC" "$ALLOW_TAILS" <<'EOF'
import sys
sys.path.insert(0, "scripts")
from profile import GROUPS as VALID_GROUPS

pmu_groups = [g for g in sys.argv[1].split(",") if g]
if not pmu_groups:
    sys.exit("exp_s1_acc_scheduler: PMU_GROUPS cannot be empty")
bad_g = [g for g in pmu_groups if g not in VALID_GROUPS]
if bad_g:
    sys.exit(f"exp_s1_acc_scheduler: unknown PMU_GROUPS {bad_g!r} (valid: {sorted(VALID_GROUPS)})")

sizes = [int(x) for x in sys.argv[2].split(",") if x]
mrs = [int(x) for x in sys.argv[3].split(",") if x]
nr, mc, nc, kc, allow_tails = (int(x) for x in sys.argv[4:9])

if nc % nr != 0:
    sys.exit(f"exp_s1_acc_scheduler: NC={nc} must be divisible by NR={nr}")
for mr in mrs:
    if mc % mr != 0:
        sys.exit(f"exp_s1_acc_scheduler: MC={mc} must be divisible by MR={mr}")
if not allow_tails:
    for n in sizes:
        if n % nr != 0 or n % kc != 0 or n % mc != 0:
            sys.exit(f"exp_s1_acc_scheduler: N={n} must be divisible by MC={mc}, NR={nr}, KC={kc} "
                     "(or set ALLOW_TAILS=1)")
        for mr in mrs:
            if n % mr != 0:
                sys.exit(f"exp_s1_acc_scheduler: N={n} is not divisible by MR={mr}")
EOF

EXP_VARS=(CORE QUICK MRS NR MC NC KC SIZES PROCESSES BLOCKS PMU_GROUPS ALLOW_TAILS BENCH_EXTRA PROFILE_BENCH_ARGS)

exp_begin exp_s1_acc_scheduler s1_acc_scheduler "$@"

IFS=, read -ra mr_list <<< "$MRS"
declare -A CAND_DIR=()
declare -A CAND_TAG=()

for mr in "${mr_list[@]}"; do
    tag="mr${mr}x${NR}"
    dir="build/s1-${tag}-$$"
    EXP_TMP+=("$dir")
    CAND_DIR[$mr]=$dir
    CAND_TAG[$mr]=$tag

    defs="-DSGEMM_V8_MR=${mr} -DSGEMM_V8_NR=${NR} -DSGEMM_V8_MC=${MC} -DSGEMM_V8_NC=${NC} -DSGEMM_V8_KC=${KC}"
    defs+=" -DSGEMM_V8_PREFETCH_A_LINES=0 -DSGEMM_V8_PREFETCH_B_LINES=0"
    defs+=" -DSGEMM_V8_PACK_A_LINES=0 -DSGEMM_V8_PACK_B_ROWS=0"
    defs+=" -DSGEMM_V8_PREFETCH_C=0 -DSGEMM_V8_SCHEDULE_FENCE=1"
    want="${mr}x${NR}/${MC}x${NC}x${KC} pfa=0 pfb=0 pka=0 pkb=0 pfc=0 fence=1"

    log "building $tag ($want) in isolated $dir (main build/ untouched)"
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
                 -DSGEMM_TUNE_SRC=src/v8_avx512_params_tuned.c \
                 -DSGEMM_TUNE_DEFS="$defs" &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-s1.log" 2>&1; then
        tail -30 "$OUT/build-s1.log"
        log "build failed for $tag (see $OUT/build-s1.log)"
        exit 1
    fi

    if [[ ! -f "$OUT/provenance.txt" ]]; then
        exp_provenance "$OUT/provenance.txt" "$dir"
    fi
    echo "$tag ($defs): bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" >> "$OUT/provenance.txt"

    check_csv="$dir/params-check.csv"
    rm -f "$check_csv"
    taskset -c "$CORE" "$dir/bench" --impl avx512_params_tuned --sizes 64 --reps 1 --warmup 0 \
        --pmu off --csv "$check_csv" > /dev/null
    python3 - "$check_csv" "$want" <<'EOF'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="")))
if len(rows) != 1 or rows[0]["params"] != sys.argv[2]:
    sys.exit(f"params mismatch: got {rows!r}, expected {sys.argv[2]!r}")
EOF

    log "verifying $tag (default edge/contract suite + SIZES=$SIZES)"
    taskset -c "$CORE" "$dir/verify" --impl avx512_params_tuned --threads 1 >> "$OUT/verify.log"
    taskset -c "$CORE" "$dir/verify" --impl avx512_params_tuned --sizes "$SIZES" --threads 1 \
        >> "$OUT/verify.log"
done

mkdir -p "$OUT/timing"
reversed=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)

for ((p = 1; p <= PROCESSES; ++p)); do
    if (( p % 2 )); then sz=$SIZES; else sz=$reversed; fi
    mapfile -t order_mrs < <(python3 - "$p" "${mr_list[@]}" <<'EOF'
import random, sys
rng = random.Random(20261209 + int(sys.argv[1]))
items = sys.argv[2:]
rng.shuffle(items)
print("\n".join(items))
EOF
    )
    log "timing round $p/$PROCESSES: MR order (${order_mrs[*]}), sizes $sz"
    for mr in "${order_mrs[@]}"; do
        tag=${CAND_TAG[$mr]}
        dir=${CAND_DIR[$mr]}
        # shellcheck disable=SC2086
        taskset -c "$CORE" "$dir/bench" --impl "avx512_params_tuned:$tag" --design rounds \
            --blocks "$BLOCKS" --sizes "$sz" --threads 1 ${BENCH_EXTRA:-} \
            --session "s1-p${p}-${tag}" --raw "$OUT/timing/raw.csv" \
            --csv "$OUT/timing/summary.csv" --meta "$OUT/timing/meta-p${p}-${tag}.json" \
            > "$OUT/timing/bench-p${p}-${tag}.txt"
    done
done

for mr in "${mr_list[@]}"; do
    tag=${CAND_TAG[$mr]}
    dir=${CAND_DIR[$mr]}
    pdir="$OUT/profile_${tag}"
    log "PMU profiling $tag ($PMU_GROUPS) on sizes $SIZES"
    python3 scripts/profile.py avx512_params_tuned --label "$tag" --bench "$dir/bench" \
        --out "$pdir" --core "$CORE" --sizes "$SIZES" --groups "$PMU_GROUPS" \
        --bench-args "$PROFILE_BENCH_ARGS"
done

python3 - "$OUT" "$SIZES" "$MRS" "$NR" "$MC" "$NC" "$KC" <<'EOF'
import csv
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
sizes = [s for s in sys.argv[2].split(",") if s]
mrs = [int(x) for x in sys.argv[3].split(",") if x]
nr, mc, nc, kc = (int(x) for x in sys.argv[4:8])

timing_rows = list(csv.DictReader(open(out / "timing" / "summary.csv", newline="")))
gflops_by = {}
for r in timing_rows:
    gflops_by.setdefault((r["label"], r["N"]), []).append(float(r["gflops"]))

pmu_by = {}
for mr in mrs:
    tag = f"mr{mr}x{nr}"
    mpath = out / f"profile_{tag}" / "metrics.csv"
    for r in csv.DictReader(open(mpath, newline="")):
        for n in sizes:
            col = f"N{n}"
            if col in r:
                pmu_by[(tag, n, r["metric"])] = float(r[col])

csv_out = out / "s1_summary.csv"
with open(csv_out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "shape", "zmm_accumulators", "b_loads_per_96x32_k", "N", "processes",
        "median_gflops", "spread_pct", "ipc", "flop_per_cycle", "peak_pct",
        "retiring_pct", "backend_pct", "fpsch_full_pct", "fprf_full_pct",
        "rob_full_pct", "lq_full_pct"
    ])
    for n in sizes:
        for mr in mrs:
            tag = f"mr{mr}x{nr}"
            vals = gflops_by.get((tag, n), [])
            med = statistics.median(vals) if vals else float("nan")
            spread = 100.0 * (max(vals) / min(vals) - 1.0) if len(vals) >= 2 and min(vals) > 0 else 0.0
            get = lambda k: pmu_by.get((tag, n, k), float("nan"))
            w.writerow([
                f"{mr}x{nr}", 2 * mr, 2 * (mc // mr), n, len(vals),
                f"{med:.4f}", f"{spread:.3f}",
                f"{get('ipc'):.4f}", f"{get('flop_cyc'):.4f}", f"{get('peak'):.2f}",
                f"{get('retiring'):.2f}", f"{get('backend'):.2f}",
                f"{get('fpsch_full'):.3f}", f"{get('fprf_full'):.3f}",
                f"{get('rob_full'):.3f}", f"{get('lq_full'):.3f}",
            ])

md = [
    "# 单核实验 S1：微内核高度 `MR`（活跃 ZMM 累加器数量）与 FP 调度器停顿受控对照\n",
    f"- 固定条件：同一 `v8`（`avx512_params_tuned`）源码、同一宏块 `MC={mc}, NC={nc}, KC={kc}`、"
    f"`pfa=0, pfb=0, pka=0, pkb=0, pfc=0, fence=1`、无尾块整除尺寸 `{','.join(sizes)}`。",
    "- 归因边界：本对照剥离了外层 `(MC, NC, KC)`、`C` 访存趟数、边缘路径与汇编/intrinsics 差异；"
    "随 `MR` 同步改变的是微内核内活跃 ZMM 累加器数 `a = 2*MR` 与每 `MCxNR` 深度步的 `B_r` 加载次数 `2*(MC/MR)`。\n",
    "| 尺寸 N | 微内核形状 | 活跃 ZMM 累加器 | B 向量加载/步 | 中位 GFLOPS（跨进程波动） | IPC | 有效 FLOP/cycle（占峰值） | 后端受限 (% 槽) | FP 调度器满 (% 周期) | FP 寄存器堆满 (% 周期) |",
    "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for r in csv.DictReader(open(csv_out, newline="")):
    md.append(
        f"| {r['N']} | `{r['shape']}` | {r['zmm_accumulators']} | {r['b_loads_per_96x32_k']} | "
        f"{float(r['median_gflops']):.2f} ({float(r['spread_pct']):.2f}%) | "
        f"{float(r['ipc']):.2f} | {float(r['flop_per_cycle']):.2f} ({float(r['peak_pct']):.1f}%) | "
        f"{float(r['backend_pct']):.1f}% | **{float(r['fpsch_full_pct']):.2f}%** | "
        f"{float(r['fprf_full_pct']):.1f}% |"
    )

md_text = "\n".join(md) + "\n"
(out / "s1_summary.md").write_text(md_text)
print("\n" + md_text)
EOF

log "S1 summary written to $OUT/s1_summary.md and $OUT/s1_summary.csv"
