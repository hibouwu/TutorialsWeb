#!/usr/bin/env bash
# Milestone M5a BRGEMM + Adaptive Split-K + Column-SUP v17 ("omp_brgemm_splitk") confirmation:
#   1. LLM / inference skinny-MN deep-K matrix family at 16T:
#      - omp_worksteal (v16) -> omp_brgemm_splitk (v17)
#      - openblas (Cooperlake AVX-512) -> omp_brgemm_splitk (v17)
#      - openblas_zen_mt (OPENBLAS_CORETYPE=Zen) -> omp_brgemm_splitk (v17 AVX-512)
#      - openblas_zen_mt (OPENBLAS_CORETYPE=Zen) -> omp_brgemm_splitk (v17 AVX2, strict AVX2-vs-AVX2)
#   2. Square MT holdout 2D-WorkSteal non-regression check (384,768,1536,2560 at 16T);
#   3. 16T Multi-Core Fused Epilogue (--epilogue bias_relu) vs two-pass 16T OpenBLAS (Cooperlake & Zen).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      BENCH_EXTRA OMP_WAIT_POLICY GOMP_SPINCOUNT COMPARISONS \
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
    SIZES_SKINNY=${SIZES_SKINNY:-1x256x4096,4x512x4096,32x1024x4096,16x4096x8192}
    SIZES_SQUARE=${SIZES_SQUARE:-384,1536}
    SIZES_EPI_MT=${SIZES_EPI_MT:-512,16x2048x2048}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    BASE_EXTRA="--warmup 1 --reps 3"
else
    SIZES_SKINNY=${SIZES_SKINNY:-1x256x4096,4x256x4096,1x512x4096,4x512x8192,32x1024x4096,4x4096x8192,16x4096x8192}
    SIZES_SQUARE=${SIZES_SQUARE:-384,768,1536,2560}
    SIZES_EPI_MT=${SIZES_EPI_MT:-512,1024,2048,16x4096x4096}
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=0; DIAG_REPS=30
    BASE_EXTRA="--warmup 2 --reps 10"
fi
BATCH=auto

EXP_VARS=(QUICK CPUS THREADS SIZES_SKINNY SIZES_SQUARE SIZES_EPI_MT CONFIDENCE THRESHOLD R0 BLOCKS)
exp_begin exp17_brgemm_splitk exp17_brgemm_splitk "$@"
exp_build

taskset -c "$CPUS" build/verify --impl omp_worksteal,omp_brgemm_splitk,openblas --threads "$THREADS" >> "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CPUS" build/verify --impl omp_brgemm_splitk --threads "$THREADS" >> "$OUT/verify.log"

# 1. Skinny-MN / Deep-K Split-K & Column-SUP workload family
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SKINNY BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare skinny_v16_vs_v17 omp_worksteal omp_brgemm_splitk
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SKINNY BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare skinny_openblas_vs_v17 openblas omp_brgemm_splitk
SIZES=$SIZES_SKINNY BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare_zen_mt skinny_openblas_zen_vs_v17 omp_brgemm_splitk avx512
SIZES=$SIZES_SKINNY BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare_zen_mt skinny_avx2_zen_vs_v17 omp_brgemm_splitk avx2

# 2. Square MT holdout 2D-WorkSteal non-regression check
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_SQUARE BENCH_EXTRA="$BASE_EXTRA" \
    paired_compare square_v16_vs_v17 omp_worksteal omp_brgemm_splitk

# 3. 16T Multi-core single-pass in-register Epilogue fusion vs two-pass 16T OpenBLAS + OMP SIMD
SGEMM_JIT_ISA=avx512 SIZES=$SIZES_EPI_MT BENCH_EXTRA="$BASE_EXTRA --epilogue bias_relu" \
    paired_compare epi16t_bias_relu_512 openblas omp_brgemm_splitk
SIZES=$SIZES_EPI_MT BENCH_EXTRA="$BASE_EXTRA --epilogue bias_relu" \
    paired_compare_zen_mt epi16t_bias_relu_zen omp_brgemm_splitk avx512

python3 - "$OUT" "$SIZES_SKINNY" "$THREADS" <<'EOF'
import collections, csv, json, math, re, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
shapes = [s for s in sys.argv[2].split(",") if s]
threads = int(sys.argv[3])

def load_med(path):
    gf, occ = {}, {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        gf.setdefault((r["label"], r["N"]), []).append(float(r["gflops"]))
        if r["occupancy"]:
            occ.setdefault((r["label"], r["N"]), []).append(float(r["occupancy"]))
    return gf, occ

def load_ci_speedup(path):
    sp = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        sp[r["N"]] = (float(r["speedup"]), 100.0 * float(r["gain_lo"]), 100.0 * float(r["gain_hi"]))
    return sp

def infer_branch_from_params(meta, p, sh, t):
    m = re.search(r"(\d+)x(\d+)/(?:auto\([^)]+\)|\d+)x\d+x(\d+).*sup(\d+)x\d+<=(\d+)", p)
    if not m:
        sys.exit(f"exp17 cannot parse omp_brgemm_splitk params: {p!r}")
    mr, nr, kc, sup_mr, sup_max = map(int, m.groups())
    m_mts = re.search(r"mtsup<=(\d+)", p)
    mt_sup = int(m_mts.group(1)) if m_mts else min(sup_max, 64)
    m_sk = re.search(r"sk=(\d+),colkc=(\d+)", p)
    force_sk = int(m_sk.group(1)) if m_sk else 0
    col_kc_ov = int(m_sk.group(2)) if m_sk else 0
    dims = [int(x) for x in sh.lower().split("x")] if "x" in sh.lower() else [int(sh)] * 3
    M, N, K = dims[0], dims[1], dims[2]
    epi_name = meta.get("epilogue", "")
    epi_alpha = float(meta.get("epilogue_alpha", 1.0))
    epi_beta = float(meta.get("epilogue_beta", 0.0))
    default_epi = (not epi_name)
    lda = K
    no_4k_alias = (lda < 1024) or ((lda % 1024) != 0)
    if default_epi and no_4k_alias and M <= sup_max and N <= sup_max and K <= sup_max and (t <= 1 or M * N * K <= mt_sup ** 3):
        return "1T-SUP"
    col_kc = col_kc_ov if col_kc_ov >= 8 else (32 if M <= sup_mr else 256)
    if force_sk <= 1 and t > 1 and M <= 3 * sup_mr and math.ceil(N / nr) >= 2 * t and epi_alpha == 1.0 and epi_beta == 0.0:
        return f"Column-SUP(kc={col_kc})"
    tiles_m = math.ceil(M / mr)
    tiles_n = math.ceil(N / nr)
    tiles_mn = tiles_m * tiles_n
    mn_elems = M * N
    k_chunks = math.ceil(K / kc)
    slice_stride = (mn_elems + 15) & ~15
    max_mem_sk = (16 * 1024 * 1024 // 4) // slice_stride if slice_stride > 0 else 16
    skinny_starved_m = (tiles_m < t and k_chunks >= 4 and mn_elems <= 65536)
    if force_sk == 1:
        sk = 1
    elif force_sk >= 2:
        sk = min(k_chunks, t, 16, force_sk, max_mem_sk) if (t > 1 and k_chunks >= 2 and max_mem_sk >= 2) else 1
    elif t > 1 and k_chunks >= 2 and max_mem_sk >= 2 and (tiles_mn < 2 * t or skinny_starved_m):
        target_sk = ((2 * t + tiles_mn - 1) // max(1, tiles_mn)) if tiles_mn < 2 * t else min(4, max(2, k_chunks // 2))
        sk = min(k_chunks, t, 16, max(2, target_sk), max_mem_sk)
    else:
        sk = 1
    if sk >= 2:
        return f"Split-K(sk={sk})"
    return "2D-WorkSteal"

def branch_distribution(comp_dir, glob_pat, sh, t):
    metas = sorted(comp_dir.glob(glob_pat))
    if not metas:
        sys.exit(f"exp17 missing {glob_pat} in {comp_dir}")
    counts = collections.Counter()
    for mp in metas:
        meta = json.load(open(mp, encoding="utf-8"))
        p = {c["label"]: c.get("params", "") for c in meta.get("candidates", [])}.get("omp_brgemm_splitk", "")
        counts[infer_branch_from_params(meta, p, sh, t)] += 1
    return ", ".join(f"{b}({c}/{len(metas)}p)" for b, c in sorted(counts.items()))

gf1, occ1 = load_med(out / "skinny_v16_vs_v17" / "summary.csv")
gf2, occ2 = load_med(out / "skinny_openblas_vs_v17" / "summary.csv")
gf3, occ3 = load_med(out / "skinny_openblas_zen_vs_v17" / "summary-zen.csv")
ci1 = load_ci_speedup(out / "skinny_v16_vs_v17" / "ci.csv")
ci2 = load_ci_speedup(out / "skinny_openblas_vs_v17" / "ci.csv")
ci3 = load_ci_speedup(out / "skinny_openblas_zen_vs_v17" / "ci.csv")
ci4 = load_ci_speedup(out / "skinny_avx2_zen_vs_v17" / "ci.csv")

md = [
    "# 实验 17：瘦长矩阵 `BRGEMM + Split-K + Column-SUP` 多后端公平对照（16T）\n",
    "| 形状 `MxNxK` | `v17(512)` 分支 | `v17(AVX2)` 分支 | `v16` (中位/占核) | `v17` (中位/占核) | `v17/v16` `S` [CI] | `OpenBLAS 512` | `v17/OB512` `S` | `OpenBLAS Zen` | `v17(512)/Zen` `S` | `v17(AVX2)/Zen` `S` |",
    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for sh in shapes:
    mech512 = branch_distribution(out / "skinny_v16_vs_v17", "meta-*.json", sh, threads)
    mechavx2 = branch_distribution(out / "skinny_avx2_zen_vs_v17", "meta-new-*.json", sh, threads)
    g16 = statistics.median(gf1[("omp_worksteal", sh)])
    o16 = statistics.median(occ1.get(("omp_worksteal", sh), [float("nan")]))
    g17 = statistics.median(gf1[("omp_brgemm_splitk", sh)])
    o17 = statistics.median(occ1.get(("omp_brgemm_splitk", sh), [float("nan")]))
    gob5 = statistics.median(gf2[("openblas", sh)])
    gobz = statistics.median(gf3[("openblas_zen_mt", sh)])
    sp1, lo1, hi1 = ci1[sh]
    sp2, _, _ = ci2[sh]
    sp3, _, _ = ci3[sh]
    sp4, _, _ = ci4[sh]
    md.append(
        f"| `{sh}` | `{mech512}` | `{mechavx2}` | {g16:.1f} ({o16:.1f}核) | **{g17:.1f}** ({o17:.1f}核) | "
        f"**{sp1:.2f}x** (`[{lo1:+.1f}%,{hi1:+.1f}%]`) | {gob5:.1f} | **{sp2:.2f}x** | "
        f"{gobz:.1f} | **{sp3:.2f}x** | **{sp4:.2f}x** |"
    )

txt = "\n".join(md) + "\n"
(out / "exp17_summary.md").write_text(txt, encoding="utf-8")
print("\n" + txt)
EOF

log "exp17_brgemm_splitk completed in $OUT"
