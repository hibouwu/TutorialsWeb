#!/usr/bin/env bash
# Single-core ablation S3 (docs/MODERN_JIT_AND_MT_PLAN.md §4.3):
#   Isolate SIMD in-register 4x4 / 8x4 transpose `pack_a` and `+64 B` inter-panel padding offset
#   against scalar `pack_a` across power-of-two (4K-aliasing prone) and neighbor odd sizes,
#   leaving v0-v13 completely untouched by compiling three isolated `v14_jit_1t.c` variants with
#   frozen `SGEMM_JIT_PLAN` geometries (`4x32/128x2048x768` AVX-512 & `8x8/192x2048x1024` AVX2).
#
# Usage:
#   scripts/measure.sh ./experiments/exp_s3_simd_pack.sh
#   QUICK=1 FORCE=1 ./experiments/exp_s3_simd_pack.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

CORE=${CORE:-2}
QUICK=${QUICK:-0}
PMU_GROUPS=${PMU_GROUPS:-G1,G5,G8}
PLAN_512=${PLAN_512:-"jit-avx512 4x32/128x2048x768 sup6x32<=0"}
PLAN_AVX2=${PLAN_AVX2:-"jit-avx2 8x8/192x2048x1024 sup6x8<=0"}

if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-512,513,1024}
    PMU_SIZES=${PMU_SIZES:-1024}
    PROCESSES=${PROCESSES:-2}
    BLOCKS=${BLOCKS:-1}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 0.5}
else
    SIZES=${SIZES:-511,512,513,1023,1024,1025,2048}
    PMU_SIZES=${PMU_SIZES:-1024,1025,2048}
    PROCESSES=${PROCESSES:-12}
    BLOCKS=${BLOCKS:-2}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 2 --reps 10}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 5}
fi

EXP_VARS=(CORE QUICK SIZES PMU_SIZES PROCESSES BLOCKS PMU_GROUPS PLAN_512 PLAN_AVX2 BENCH_EXTRA PROFILE_BENCH_ARGS)
exp_begin exp_s3_simd_pack s3_simd_pack "$@"

declare -A V_DIR=()
declare -A V_DEFS=(
    [scalar]="-DSGEMM_EXP_SIMD_PACK_A=0 -DSGEMM_EXP_PANEL_PAD64=0"
    [simd]="-DSGEMM_EXP_SIMD_PACK_A=1 -DSGEMM_EXP_PANEL_PAD64=0"
    [simd_pad64]="-DSGEMM_EXP_SIMD_PACK_A=1 -DSGEMM_EXP_PANEL_PAD64=1"
)
VARIANTS=(scalar simd simd_pad64)

for v in "${VARIANTS[@]}"; do
    dir="build/s3-${v}-$$"
    EXP_TMP+=("$dir")
    V_DIR[$v]=$dir
    log "building pack variant=$v in $dir"
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
                 -DSGEMM_TUNE_SRC=src/v14_jit_1t.c -DSGEMM_TUNE_DEFS="${V_DEFS[$v]}" &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-s3.log" 2>&1; then
        tail -30 "$OUT/build-s3.log"
        exit 1
    fi
    [[ ! -f "$OUT/provenance.txt" ]] && exp_provenance "$OUT/provenance.txt" "$dir"
    echo "$v (${V_DEFS[$v]}): bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" >> "$OUT/provenance.txt"
    SGEMM_JIT_ISA=avx512 SGEMM_JIT_PLAN="$PLAN_512" taskset -c "$CORE" "$dir/verify" --impl jit_1t --sizes 65,512,513 >> "$OUT/verify.log"
    SGEMM_JIT_ISA=avx2   SGEMM_JIT_PLAN="$PLAN_AVX2" taskset -c "$CORE" "$dir/verify" --impl jit_1t --sizes 65,512,513 >> "$OUT/verify.log"
done

mkdir -p "$OUT/timing"
reversed=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)

for ((p = 1; p <= PROCESSES; ++p)); do
    if (( p % 2 )); then sz=$SIZES; else sz=$reversed; fi
    mapfile -t order_v < <(python3 - "$p" "${VARIANTS[@]}" <<'EOF'
import random, sys
rng = random.Random(20261210 + int(sys.argv[1]))
items = sys.argv[2:]
rng.shuffle(items)
print("\n".join(items))
EOF
    )
    for arch in 512 avx2; do
        plan_str=$([[ $arch == 512 ]] && echo "$PLAN_512" || echo "$PLAN_AVX2")
        isa_env=$([[ $arch == 512 ]] && echo "avx512" || echo "avx2")
        for v in "${order_v[@]}"; do
            tag="${arch}_${v}"
            meta_f="$OUT/timing/meta-p${p}-${tag}.json"
            # shellcheck disable=SC2086
            SGEMM_JIT_ISA="$isa_env" SGEMM_JIT_PLAN="$plan_str" taskset -c "$CORE" "${V_DIR[$v]}/bench" \
                --impl "jit_1t:${tag}" --design rounds --blocks "$BLOCKS" --sizes "$sz" \
                --threads 1 ${BENCH_EXTRA:-} --session "s3-p${p}-${tag}" \
                --raw "$OUT/timing/raw.csv" --csv "$OUT/timing/summary.csv" \
                --meta "$meta_f" > "$OUT/timing/bench-p${p}-${tag}.txt"
            python3 - "$meta_f" "$plan_str" "$tag" <<'EOF'
import json, sys
meta = json.load(open(sys.argv[1]))
want, tag = sys.argv[2], sys.argv[3]
got = {c["label"]: c.get("params", "") for c in meta["candidates"]}.get(tag, "")
if got != want:
    sys.exit(f"S3 frozen plan mismatch for {tag}: expected {want!r}, got {got!r}")
EOF
        done
    done
done

for arch in 512 avx2; do
    plan_str=$([[ $arch == 512 ]] && echo "$PLAN_512" || echo "$PLAN_AVX2")
    isa_env=$([[ $arch == 512 ]] && echo "avx512" || echo "avx2")
    for v in "${VARIANTS[@]}"; do
        tag="${arch}_${v}"
        SGEMM_JIT_ISA="$isa_env" SGEMM_JIT_PLAN="$plan_str" python3 scripts/profile.py jit_1t --label "$tag" \
            --bench "${V_DIR[$v]}/bench" --out "$OUT/profile_${tag}" --core "$CORE" \
            --sizes "$PMU_SIZES" --groups "$PMU_GROUPS" --bench-args "$PROFILE_BENCH_ARGS"
    done
done

python3 - "$OUT" "$SIZES" "$PROCESSES" <<'EOF'
import csv, math, re, statistics, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from tier2_ci import t_ppf

out = Path(sys.argv[1])
sizes = [s for s in sys.argv[2].split(",") if s]
n_proc = int(sys.argv[3])
if n_proc < 2:
    sys.exit(f"S3 paired analysis requires PROCESSES >= 2 (got {n_proc})")

rows = list(csv.DictReader(open(out / "timing" / "summary.csv", newline="")))
if not rows or "session_id" not in rows[0]:
    sys.exit("S3 timing/summary.csv missing required 'session_id' column")
gf = {}
by_proc = {}
sess_re = re.compile(r"^s3-p(\d+)-")
for r in rows:
    val = float(r["gflops"])
    if not math.isfinite(val) or val <= 0.0:
        sys.exit(f"S3 non-positive/non-finite gflops in row: {r}")
    gf.setdefault((r["label"], r["N"]), []).append(val)
    m = sess_re.match(r["session_id"])
    if not m:
        sys.exit(f"S3 unexpected session_id {r['session_id']!r}")
    key = (int(m.group(1)), r["label"], r["N"])
    if key in by_proc:
        sys.exit(f"S3 duplicate summary row for {key}")
    by_proc[key] = val

def paired_ci(base_tag, new_tag, n):
    deltas = []
    for p in range(1, n_proc + 1):
        kb = (p, base_tag, n)
        kn = (p, new_tag, n)
        if kb not in by_proc or kn not in by_proc:
            sys.exit(f"S3 missing paired process {p} for {base_tag} vs {new_tag} at N={n}")
        deltas.append(math.log(by_proc[kn] / by_proc[kb]))
    md_d = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    tq = t_ppf(0.975, len(deltas) - 1)
    hw = tq * sd / math.sqrt(len(deltas))
    return 100.0 * math.expm1(md_d), 100.0 * math.expm1(md_d - hw), 100.0 * math.expm1(md_d + hw)

csv_out = out / "s3_summary.csv"
md = [
    "# 单核实验 S3：SIMD 寄存器转置 `pack_a` 与 `+64 B` 微面板错位配对消融对照\n",
    "| 架构配置 | 尺寸 N | `scalar` | `simd` (`simd/scalar` 95% CI) | `simd_pad64` (`pad64/simd` 纯错位增量 95% CI) | 总增益 (`pad64/scalar`) |",
    "| :--- | ---: | ---: | ---: | ---: | ---: |",
]
with open(csv_out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["arch", "N", "scalar_gflops", "simd_gflops", "simd_gain_pct", "simd_ci_lo", "simd_ci_hi",
                "simd_pad64_gflops", "pad64_inc_gain_pct", "pad64_ci_lo", "pad64_ci_hi", "total_gain_vs_scalar_pct"])
    for arch in ("512", "avx2"):
        for n in sizes:
            m_sc = statistics.median(gf.get((f"{arch}_scalar", n), [float("nan")]))
            m_si = statistics.median(gf.get((f"{arch}_simd", n), [float("nan")]))
            m_pd = statistics.median(gf.get((f"{arch}_simd_pad64", n), [float("nan")]))
            g_si, lo_si, hi_si = paired_ci(f"{arch}_scalar", f"{arch}_simd", n)
            g_pd, lo_pd, hi_pd = paired_ci(f"{arch}_simd", f"{arch}_simd_pad64", n)
            g_tot, _, _ = paired_ci(f"{arch}_scalar", f"{arch}_simd_pad64", n)
            w.writerow([arch, n, f"{m_sc:.4f}", f"{m_si:.4f}", f"{g_si:+.3f}", f"{lo_si:+.3f}", f"{hi_si:+.3f}",
                        f"{m_pd:.4f}", f"{g_pd:+.3f}", f"{lo_pd:+.3f}", f"{hi_pd:+.3f}", f"{g_tot:+.3f}"])
            md.append(f"| `{arch}` | {n} | {m_sc:.2f} | {m_si:.2f} (`{g_si:+.2f}% [{lo_si:+.2f}%, {hi_si:+.2f}%]`) | "
                      f"{m_pd:.2f} (`{g_pd:+.2f}% [{lo_pd:+.2f}%, {hi_pd:+.2f}%]`) | `{g_tot:+.2f}%` |")

txt = "\n".join(md) + "\n"
(out / "s3_summary.md").write_text(txt)
print("\n" + txt)
EOF
