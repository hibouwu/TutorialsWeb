#!/usr/bin/env bash
# Multi-core Tier 1 scaling curve (v8 1T baseline + v10..v13 across 1T, 4T, 8T 8+0, 8T 4+4, 16T 8+8)
# alongside both multi-threaded OpenBLAS references (Cooperlake AVX-512 and Zen AVX2).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

QUICK=${QUICK:-0}
PROCESSES=${PROCESSES:-2}
ALLOW_DEFAULTS=${ALLOW_DEFAULTS:-0}
LOCKED_MT=${LOCKED_MT:-}

if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-64,128}; BLOCKS=${BLOCKS:-1}; MAX_SECONDS=${MAX_SECONDS:-0.5}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
else
    SIZES=${SIZES:-64,128,256,512,1023,1024,1025,2048,3072,4096}
    BLOCKS=${BLOCKS:-4}; MAX_SECONDS=${MAX_SECONDS:-10}
    BENCH_EXTRA=${BENCH_EXTRA:-}
fi

EXP_VARS=(LOCKED_MT SIZES PROCESSES BLOCKS MAX_SECONDS BENCH_EXTRA QUICK ALLOW_DEFAULTS)

if [[ -z $LOCKED_MT ]]; then
    LOCKED_MT=$(ls -t "results/$HOST"/search_mt/*/locked_mt.json 2>/dev/null | head -1 || true)
fi

if [[ -z $LOCKED_MT || ! -f $LOCKED_MT ]]; then
    if [[ $ALLOW_DEFAULTS == 1 ]]; then
        echo "curve_mt: locked_mt.json not found; using source/header defaults (ALLOW_DEFAULTS=1)" >&2
        EXP_INFORMAL=1
        LOCKED_MT=""
    else
        echo "curve_mt: locked_mt.json not found (set LOCKED_MT=... or ALLOW_DEFAULTS=1)" >&2
        exit 1
    fi
fi

exp_begin curve_mt curve_mt "$@"
if [[ -z $LOCKED_MT ]]; then
    exp_require_locked v8 v10 v11 v12 v13 || true
else
    exp_require_locked v8
fi
exp_build

mt_flags_for_topo() {
    local topo=$1 versions=$2 mode=${3:-flags}
    python3 - "$LOCKED_MT" "$topo" "$versions" "$mode" "$ALLOW_DEFAULTS" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import search as S

lock_path, topo, ver_csv, mode, allow_def = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "1"
data = json.loads(Path(lock_path).read_text(encoding="utf-8"))["locked"] if lock_path else {}
vers = [v for v in ver_csv.split(",") if v]
flags = []
want = {}
for v in vers:
    impl, src, _, _, _ = S.VERSIONS[v]
    if v in data and topo in data[v]:
        c = data[v][topo]["cand"]
    elif allow_def:
        if v in data and data[v]:
            fallback_tp = "8T_8p0" if "8T_8p0" in data[v] else next(iter(data[v]))
            c = data[v][fallback_tp]["cand"]
        else:
            c = S.source_defaults(v, src)
            c.update(S.locked_values(v) or {})
    else:
        sys.exit(f"curve_mt: missing exact locked_mt entry for ({v}, {topo})")
    mv = v.upper()
    flags.extend(f"-DSGEMM_{mv}_{S.MACRO[k]}={c[k]}" for k in sorted(c))
    want[impl] = S.params_str(v, c)
if mode == "flags":
    print(" ".join(flags))
else:
    for impl, p in want.items():
        print(f"{impl}\t{p}")
EOF
}

build_mt_bin() {
    local dir=$1 topo=$2 vers=$3
    local flags params_list
    flags=$(mt_flags_for_topo "$topo" "$vers" flags) || exit 1
    params_list=$(mt_flags_for_topo "$topo" "$vers" params) || exit 1
    log "building $dir for topology $topo ($vers): $flags"
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" \
                 -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-mt.log" 2>&1; then
        log "build failed for $topo (see $OUT/build-mt.log)"
        exit 1
    fi
    while IFS=$'\t' read -r impl expected; do
        local chk="$dir/params-$impl.csv"
        rm -f "$chk"
        taskset -c 2 "$dir/bench" --impl "$impl" --sizes 64 --reps 1 --warmup 0 --pmu off --csv "$chk" >/dev/null
        python3 - "$chk" "$impl" "$expected" <<'EOF'
import csv, sys
path, impl, want = sys.argv[1:]
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
got = [r["params"] for r in rows]
if got != [want]:
    sys.exit(f"control params mismatch for {impl}: got {got}, expected {[want]}")
EOF
    done <<< "$params_list"
    echo "mt build $dir ($topo): bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" >> "$OUT/provenance.txt"
}

check_mt_meta() {
    local meta=$1 expect_t=$2 expect_core=$3
    python3 - "$meta" "$expect_t" "$expect_core" <<'EOF'
import json, sys
path, expect_t, expect_core = sys.argv[1], int(sys.argv[2]), sys.argv[3]
m = json.load(open(path, encoding="utf-8"))
if m.get("threads") != expect_t:
    sys.exit(f"{path}: threads={m.get('threads')} != {expect_t}")
place = m.get("placement_start", {}).get("kind")
if place != "pinned_1to1":
    sys.exit(f"{path}: placement_start.kind={place!r} != 'pinned_1to1'")
cfg = m.get("openblas_config", "")
if expect_core != "-" and expect_core not in cfg:
    sys.exit(f"{path}: expected {expect_core!r} in openblas_config={cfg!r}")
if expect_t > 1 and m.get("openblas_parallel_mode") != 2:
    sys.exit(f"{path}: expected openblas_parallel_mode=2 (OpenMP), got {m.get('openblas_parallel_mode')}")
EOF
}

bin_8p0="build/curve-mt-8p0-$$"
bin_4p4="build/curve-mt-4p4-$$"
bin_16t="build/curve-mt-16t-$$"
EXP_TMP+=("$bin_8p0" "$bin_4p4" "$bin_16t")

build_mt_bin "$bin_8p0" "8T_8p0" "v10,v11,v12,v13"
build_mt_bin "$bin_4p4" "8T_4p4" "v12,v13"
build_mt_bin "$bin_16t" "16T_8p8" "v10,v11,v12,v13"

taskset -c 2 build/verify --impl avx512_params_tuned,omp_ic --threads 1 >> "$OUT/verify.log"
taskset -c 0-3 "$bin_8p0/verify" --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,openblas --threads 4 >> "$OUT/verify.log"
taskset -c 0-7 "$bin_8p0/verify" --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,openblas --threads 8 >> "$OUT/verify.log"
taskset -c 0-3,8-11 "$bin_4p4/verify" --impl omp_ic_jr,omp_ccd,openblas --threads 8 >> "$OUT/verify.log"
taskset -c 0-15 "$bin_16t/verify" --impl omp_ic,omp_shared_b,omp_ic_jr,omp_ccd,openblas --threads 16 >> "$OUT/verify.log"

reversed=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
order_for() { if (( $1 % 2 )); then echo "$SIZES"; else echo "$reversed"; fi; }

run_topo_curve() {
    local topo=$1 cpus=$2 T=$3 bin=$4 custom_csv=$5
    local labeled=()
    IFS=, read -ra arr <<< "$custom_csv"
    for name in "${arr[@]}"; do
        labeled+=("${name}:${name}@${topo}")
    done
    labeled+=("openblas:openblas_cooperlake@${topo}")
    local impl_arg
    impl_arg=$(IFS=,; echo "${labeled[*]}")

    for ((p = 1; p <= PROCESSES; ++p)); do
        local sz
        sz=$(order_for "$p")
        log "curve_mt [$topo T=$T cpus=$cpus] process $p/$PROCESSES (main + Cooperlake)"
        # shellcheck disable=SC2086
        OPENBLAS_CORETYPE=Cooperlake taskset -c "$cpus" "$bin/bench" --impl "$impl_arg" \
            --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads "$T" \
            --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA:-} --session "curve_mt-${topo}-p${p}" \
            --raw "$OUT/raw.csv" --csv "$OUT/summary.csv" --meta "$OUT/meta-${topo}-main-p${p}.json" \
            > "$OUT/bench-${topo}-main-p${p}.txt"
        check_mt_meta "$OUT/meta-${topo}-main-p${p}.json" "$T" "Cooperlake"

        log "curve_mt [$topo T=$T cpus=$cpus] process $p/$PROCESSES (OPENBLAS_CORETYPE=Zen)"
        # shellcheck disable=SC2086
        OPENBLAS_CORETYPE=Zen taskset -c "$cpus" "$bin/bench" --impl "openblas:openblas_zen@${topo}" \
            --design rounds --blocks "$BLOCKS" --sizes "$sz" --threads "$T" \
            --max-seconds "$MAX_SECONDS" ${BENCH_EXTRA:-} --session "curve_mt-${topo}-zen-p${p}" \
            --raw "$OUT/raw.csv" --csv "$OUT/summary.csv" --meta "$OUT/meta-${topo}-zen-p${p}.json" \
            > "$OUT/bench-${topo}-zen-p${p}.txt"
        check_mt_meta "$OUT/meta-${topo}-zen-p${p}.json" "$T" "Zen"
    done
}

run_topo_curve "1T" "2" 1 "build" "avx512_params_tuned,omp_ic"
run_topo_curve "4T_4p0" "0-3" 4 "$bin_8p0" "omp_ic,omp_shared_b,omp_ic_jr,omp_ccd"
run_topo_curve "8T_8p0" "0-7" 8 "$bin_8p0" "omp_ic,omp_shared_b,omp_ic_jr,omp_ccd"
run_topo_curve "8T_4p4" "0-3,8-11" 8 "$bin_4p4" "omp_ic_jr,omp_ccd"
run_topo_curve "16T_8p8" "0-15" 16 "$bin_16t" "omp_ic,omp_shared_b,omp_ic_jr,omp_ccd"

order_labels=$(python3 - "$OUT/summary.csv" <<'EOF'
import csv, sys
seen = []
for r in csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")):
    if r["label"] not in seen:
        seen.append(r["label"])
print(",".join(seen))
EOF
)

python3 scripts/curve_report.py "$OUT/summary.csv" --order "$order_labels" -o "$OUT/curve_mt.md" >/dev/null
python3 - "$OUT/summary.csv" "$OUT/curve_mt_scaling.md" <<'EOF'
import csv, statistics, sys
from collections import defaultdict

rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
g = defaultdict(list)
for r in rows:
    g[(r["label"], int(r["N"]))] .append(float(r["gflops"]))
med = {k: statistics.median(v) for k, v in g.items()}
sizes = sorted({n for _, n in med})
labels = sorted({lab for lab, _ in med})

lines = [
    "# Strong Scaling Relative to avx512_params_tuned@1T (v8)",
    "",
    "| Label | " + " | ".join(f"N={n}" for n in sizes) + " |",
    "| :--- | " + " | ".join("---:" for _ in sizes) + " |",
]
for lab in labels:
    cells = []
    for n in sizes:
        base = med.get(("avx512_params_tuned@1T", n))
        val = med.get((lab, n))
        cells.append(f"{val / base:.2f}x ({val:.1f})" if base and val else "—")
    lines.append(f"| `{lab}` | " + " | ".join(cells) + " |")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(lines) + "\n")
EOF
python3 scripts/plot.py "$OUT/summary.csv" -o "$OUT/curve_mt_all.svg"
log "curve_mt finished: $OUT/curve_mt.md, $OUT/curve_mt_scaling.md, $OUT/curve_mt_all.svg"
