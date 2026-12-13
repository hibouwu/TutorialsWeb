#!/usr/bin/env bash
# Full modern single-core & multi-topology scaling curves (`v7`..`v9`, `v13`, `v14`..`v18`)
# against all matched OpenBLAS backends (`openblas_avx2`, `Cooperlake` AVX-512, `Zen` MT):
#   1. 1T curve across N in {32..4096}:
#      avx2_params_tuned (v7), jit_1t_avx2, openblas_avx2,
#      avx512_params_tuned (v8), avx512_asm (v9), jit_1t_avx512, openblas_cooperlake;
#   2. Multi-core scaling curves across 1T, 4T_4p0, 8T_8p0, 8T_4p4, 10T_8p2, 16T_8p8
#      on N in {32..6144}:
#      v8@1T, omp_ccd (v13), omp_jit_ccd (v15), omp_worksteal (v16), omp_brgemm_splitk (v17),
#      omp_prepack_nt (v18), v18_prepack@16T, omp_worksteal_avx2@16T, omp_prepack_nt_avx2@16T,
#      openblas_cooperlake, and openblas_zen (OPENBLAS_CORETYPE=Zen).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
PROCESSES=${PROCESSES:-2}

if [[ $QUICK == 1 ]]; then
    SIZES_1T=${SIZES_1T:-64,256}
    SIZES_MT_1T=${SIZES_MT_1T:-64,256,1024}
    SIZES_MT=${SIZES_MT:-64,256,1024}
    BLOCKS=${BLOCKS:-1}; MAX_SECONDS=${MAX_SECONDS:-0.3}
    BENCH_EXTRA="--warmup 1 --reps 2"
else
    SIZES_1T=${SIZES_1T:-32,64,128,256,511,512,513,1023,1024,1025,2048,4096}
    SIZES_MT_1T=${SIZES_MT_1T:-32,64,128,256,512,1023,1024,1025,2048,3072,4096}
    SIZES_MT=${SIZES_MT:-32,64,128,256,512,1023,1024,1025,2048,3072,4096,5120,6144}
    BLOCKS=${BLOCKS:-3}; MAX_SECONDS=${MAX_SECONDS:-6}
    BENCH_EXTRA="--warmup 1 --reps 5"
fi

EXP_VARS=(QUICK CORE PROCESSES SIZES_1T SIZES_MT BLOCKS MAX_SECONDS BENCH_EXTRA)
exp_begin exp_modern_curves exp_modern_curves "$@"
exp_require_locked v7 v8 v9 v13
exp_build

check_curve_meta() {
    local meta=$1 expect_t=$2 expect_core=$3 expect_isa=$4
    python3 - "$meta" "$expect_t" "$expect_core" "$expect_isa" <<'EOF'
import json, sys
path, expect_t, expect_core, expect_isa = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
m = json.load(open(path, encoding="utf-8"))
if m.get("threads") != expect_t:
    sys.exit(f"{path}: threads={m.get('threads')} != {expect_t}")
if m.get("placement_start", {}).get("kind") != "pinned_1to1":
    sys.exit(f"{path}: placement != pinned_1to1")
cfg = m.get("openblas_config", "")
if expect_core != "-" and expect_core not in cfg:
    sys.exit(f"{path}: expected {expect_core!r} in openblas_config={cfg!r}")
if expect_core != "-" and expect_t > 1 and m.get("openblas_parallel_mode") != 2:
    sys.exit(f"{path}: expected openblas_parallel_mode=2, got {m.get('openblas_parallel_mode')}")
for c in m.get("candidates", []):
    p = str(c.get("params", ""))
    if "fallback-scalar" in p:
        sys.exit(f"{path}: candidate {c['label']} degraded to scalar fallback ({p!r})")
    if expect_isa != "-" and c["impl"] in ("jit_1t", "omp_jit_ccd", "omp_worksteal", "omp_brgemm_splitk", "omp_prepack_nt"):
        if not p.startswith(f"jit-{expect_isa}"):
            sys.exit(f"{path}: candidate {c['label']} expected jit-{expect_isa}, got {p!r}")
EOF
}

rev_1t=$(tr , '\n' <<< "$SIZES_1T" | tac | paste -sd, -)
rev_mt=$(tr , '\n' <<< "$SIZES_MT" | tac | paste -sd, -)

# ---- Part 1: Single-Core Modern & Static Curve (AVX2 + AVX-512) -------------------------
for ((p = 1; p <= PROCESSES; ++p)); do
    sz=$SIZES_1T; (( p % 2 == 0 )) && sz=$rev_1t
    log "curve_1t process $p/$PROCESSES (AVX-512 + static + openblas_avx2 + Cooperlake)"
    # shellcheck disable=SC2086
    SGEMM_JIT_ISA=avx512 OPENBLAS_CORETYPE=Cooperlake taskset -c "$CORE" build/bench \
        --impl "avx2_params_tuned,openblas_avx2,avx512_params_tuned,avx512_asm,jit_1t:jit_1t_avx512,openblas:openblas_cooperlake" \
        --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads 1 \
        --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA} --session "mcurve1t-main-p${p}" \
        --raw "$OUT/raw_1t.csv" --csv "$OUT/summary_1t.csv" --meta "$OUT/meta-1t-main-p${p}.json" \
        > "$OUT/bench-1t-main-p${p}.txt"
    check_curve_meta "$OUT/meta-1t-main-p${p}.json" 1 "Cooperlake" "avx512"

    log "curve_1t process $p/$PROCESSES (strict AVX2 jit_1t)"
    # shellcheck disable=SC2086
    SGEMM_JIT_ISA=avx2 taskset -c "$CORE" build/bench \
        --impl "jit_1t:jit_1t_avx2" \
        --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads 1 \
        --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA} --session "mcurve1t-avx2-p${p}" \
        --raw "$OUT/raw_1t.csv" --csv "$OUT/summary_1t.csv" --meta "$OUT/meta-1t-avx2-p${p}.json" \
        > "$OUT/bench-1t-avx2-p${p}.txt"
    check_curve_meta "$OUT/meta-1t-avx2-p${p}.json" 1 "-" "avx2"
done

ORDER_1T="avx2_params_tuned,jit_1t_avx2,openblas_avx2,avx512_params_tuned,avx512_asm,jit_1t_avx512,openblas_cooperlake"
python3 scripts/curve_report.py "$OUT/summary_1t.csv" --order "$ORDER_1T" -o "$OUT/curve_modern_1t.md" >/dev/null
python3 scripts/plot.py "$OUT/summary_1t.csv" -o "$OUT/curve_modern_1t.svg"

# ---- Part 2: Multi-Core & Multi-Topology Scaling Curves ---------------------------------
run_mt_topo() {
    local topo=$1 cpus=$2 T=$3 custom_csv=$4 extra_16t=${5:-0} topo_sizes=${6:-$SIZES_MT}
    local topo_rev
    topo_rev=$(tr , '\n' <<< "$topo_sizes" | tac | paste -sd, -)
    local labeled=()
    IFS=, read -ra arr <<< "$custom_csv"
    for spec in "${arr[@]}"; do
        if [[ $spec == *:* ]]; then
            labeled+=("${spec}@${topo}")
        else
            labeled+=("${spec}:${spec}@${topo}")
        fi
    done
    labeled+=("openblas:openblas_cooperlake@${topo}")
    local impl_arg
    impl_arg=$(IFS=,; echo "${labeled[*]}")

    for ((p = 1; p <= PROCESSES; ++p)); do
        local sz=$topo_sizes
        (( p % 2 == 0 )) && sz=$topo_rev
        log "curve_mt [$topo T=$T cpus=$cpus] process $p/$PROCESSES (AVX-512 + Cooperlake)"
        # shellcheck disable=SC2086
        SGEMM_JIT_ISA=avx512 OPENBLAS_CORETYPE=Cooperlake taskset -c "$cpus" build/bench \
            --impl "$impl_arg" --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads "$T" \
            --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA} --session "mcurvemt-${topo}-main-p${p}" \
            --raw "$OUT/raw_mt.csv" --csv "$OUT/summary_mt.csv" \
            --meta "$OUT/meta-${topo}-main-p${p}.json" > "$OUT/bench-${topo}-main-p${p}.txt"
        check_curve_meta "$OUT/meta-${topo}-main-p${p}.json" "$T" "Cooperlake" "avx512"

        log "curve_mt [$topo T=$T cpus=$cpus] process $p/$PROCESSES (OPENBLAS_CORETYPE=Zen)"
        # shellcheck disable=SC2086
        OPENBLAS_CORETYPE=Zen taskset -c "$cpus" build/bench \
            --impl "openblas:openblas_zen@${topo}" --design rounds --blocks "$BLOCKS" \
            --sizes "$sz" --threads "$T" --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA} \
            --session "mcurvemt-${topo}-zen-p${p}" --raw "$OUT/raw_mt.csv" \
            --csv "$OUT/summary_mt.csv" --meta "$OUT/meta-${topo}-zen-p${p}.json" \
            > "$OUT/bench-${topo}-zen-p${p}.txt"
        check_curve_meta "$OUT/meta-${topo}-zen-p${p}.json" "$T" "Zen" "-"

        if [[ $extra_16t == 1 ]]; then
            log "curve_mt [$topo T=$T cpus=$cpus] process $p/$PROCESSES (strict AVX2 v16 & v18)"
            # shellcheck disable=SC2086
            SGEMM_JIT_ISA=avx2 taskset -c "$cpus" build/bench \
                --impl "omp_worksteal:omp_worksteal_avx2@${topo},omp_prepack_nt:omp_prepack_nt_avx2@${topo}" \
                --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads "$T" \
                --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA} --session "mcurvemt-${topo}-avx2-p${p}" \
                --raw "$OUT/raw_mt.csv" --csv "$OUT/summary_mt.csv" \
                --meta "$OUT/meta-${topo}-avx2-p${p}.json" > "$OUT/bench-${topo}-avx2-p${p}.txt"
            check_curve_meta "$OUT/meta-${topo}-avx2-p${p}.json" "$T" "-" "avx2"
        fi
    done
}

run_mt_topo "1T" "$CORE" 1 "avx512_params_tuned,jit_1t" 0 "$SIZES_MT_1T"
run_mt_topo "4T_4p0" "0-3" 4 "omp_ccd,omp_jit_ccd,omp_worksteal,omp_prepack_nt" 0
run_mt_topo "8T_8p0" "0-7" 8 "omp_ccd,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt" 0
run_mt_topo "8T_4p4" "0-3,8-11" 8 "omp_ccd,omp_jit_ccd,omp_worksteal,omp_prepack_nt" 0
run_mt_topo "10T_8p2" "0-7,8-9" 10 "omp_jit_ccd,omp_worksteal,omp_prepack_nt" 0
run_mt_topo "16T_8p8" "0-15" 16 \
    "omp_ccd,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt,omp_prepack_nt+prepack:v18_prepack" 1

order_mt=$(python3 - "$OUT/summary_mt.csv" <<'EOF'
import csv, sys
seen = []
for r in csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")):
    if r["label"] not in seen:
        seen.append(r["label"])
print(",".join(seen))
EOF
)
python3 scripts/curve_report.py "$OUT/summary_mt.csv" --order "$order_mt" -o "$OUT/curve_modern_mt.md" >/dev/null

python3 - "$OUT/summary_mt.csv" "$OUT/summary_16t.csv" "$OUT/curve_modern_scaling.md" <<'EOF'
import csv, statistics, sys
from collections import defaultdict

src, dst_16t, dst_md = sys.argv[1], sys.argv[2], sys.argv[3]
rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
rows_16t = [r for r in rows if r["label"].endswith("@16T_8p8")]
with open(dst_16t, "w", newline="", encoding="utf-8") as cf:
    w = csv.DictWriter(cf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows_16t)

g = defaultdict(list)
for r in rows:
    g[(r["label"], int(r["N"]))].append(float(r["gflops"]))
med = {k: statistics.median(v) for k, v in g.items()}
sizes = sorted({n for _, n in med})
labels = []
for r in rows:
    if r["label"] not in labels:
        labels.append(r["label"])

lines = [
    "# Modern Multi-Topology Strong Scaling Relative to `jit_1t@1T` (GFLOPS & Speedup)",
    "",
    "| Label | " + " | ".join(f"N={n}" for n in sizes) + " |",
    "| :--- | " + " | ".join("---:" for _ in sizes) + " |",
]
for lab in labels:
    cells = []
    for n in sizes:
        base = med.get(("jit_1t@1T", n))
        val = med.get((lab, n))
        cells.append(f"{val / base:.2f}x ({val:.1f})" if base and val else "—")
    lines.append(f"| `{lab}` | " + " | ".join(cells) + " |")
open(dst_md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
EOF

python3 scripts/plot.py "$OUT/summary_16t.csv" -o "$OUT/curve_modern_16t.svg"
python3 scripts/plot.py "$OUT/summary_mt.csv" -o "$OUT/curve_modern_mt_all.svg"
log "exp_modern_curves completed in $OUT"
