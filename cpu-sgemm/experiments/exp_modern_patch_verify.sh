#!/usr/bin/env bash
# Targeted ~24-Minute Locked-Frequency Incremental Patch Verification Suite:
#   Verifies the 7 empirical refinements discovered from the 6-hour formal run (20261212-074532):
#     1. `jit_solver` multi-core shared-L3 anchor unlocked to `KC=512, NC=1536` (`J3_lock_mt`);
#     2. Baseline-safe pure-SSE 4/6/8 register-transpose `pack_a` enabled by default (`v14`-`v18`);
#     3. `v14` single-M-block wide-N L2-bounded `(pc outer, jc=8*NR inner)` + 4-panel `pack_b`
#        and balanced `4+4` YMM split on `M=7..8` (fixing `8x2048x256` & `16x4096x512` on AVX2);
#     4. `v16` deterministic domain-slice barrier merge (2 explicit barriers per single window,
#        fixing `N=384`);
#     5. `v17`/`v18` row-reuse-adaptive `Column-SUP` `kc_sup` (`32` at `M<=sup_mr`, `256` at `M>sup_mr`);
#     6. `v17`/`v18` `(s, tn)` column-grouped `Split-K` trigger for row-starved `M=32` (`32x1024x4096`)
#        with zero redundant `pack_b` across row tiles;
#     7. `v17`/`v18` general 2D reuse of `v16`'s barrier-free 2-slot work-stealing engine + `v18_prepack`
#        L2-bounded `K` chunking on wide-N multi-row skinny shapes (`16x4096x8192`).
#
# Formal locked-frequency invocation (~25 min at 2.401 GHz):
#   sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh
#   ./scripts/measure.sh ./experiments/exp_modern_patch_verify.sh
#
# Fast end-to-end smoke rehearsal (~1-2 min):
#   QUICK=1 FORCE=1 ./experiments/exp_modern_patch_verify.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE BENCH \
      BENCH_EXTRA SIZES_SKINNY SIZES_SQUARE SIZES_EPI_MT \
      OMP_WAIT_POLICY GOMP_SPINCOUNT COMPARISONS \
      SGEMM_JIT_PLAN SGEMM_JIT_MT_PLAN SGEMM_JIT_ISA SGEMM_JIT_SUP_MAX \
      SGEMM_JIT_MT_SUP_MAX SGEMM_SPLITK_FACTOR SGEMM_COL_SUP_KC \
      SGEMM_V18_NC_NT SGEMM_NT_THRESHOLD_BYTES || true

QUICK=${QUICK:-0}
CORE=${CORE:-2}
CCD_4_0=${CCD_4_0:-0-3}
CCD_4_4=${CCD_4_4:-0-3,8-11}
CCD_8_8=${CCD_8_8:-0-15}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN=0
STRICT_CI=1

if [[ $QUICK == 1 ]]; then
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-2}; BLOCKS=${BLOCKS:-1}; DIAG=0; DIAG_REPS=5
    LOCK_ROUNDS=2
    CURVE_PROCS=1; CURVE_BLOCKS=1; CURVE_MAX_S=0.3; CURVE_EXTRA="--warmup 1 --reps 2"
    SIZES_AA_1T="512"
    SIZES_AA_16T="1024"
    SIZES_V14_SKINNY="8x2048x256,16x4096x512"
    SIZES_V14_EPI="512,1024,16x4096x512"
    SIZES_V14_HOLD="513,1025"
    SIZES_V16_4P4="384,1056"
    SIZES_V16_16T="384,1025,1056,1536"
    SIZES_V18_PREPACK="8x4096x4096,16x4096x8192,1024"
    SIZES_V18_LARGE="3840,4096"
    SIZES_CURVE_16T="64,256,1024,2048"
    PAIR_EXTRA="--warmup 1 --reps 3"
    LARGE_EXTRA="--warmup 1 --reps 2"
else
    R0=${R0:-12}; MAX_SESSIONS=${MAX_SESSIONS:-12}; BLOCKS=${BLOCKS:-2}; DIAG=0; DIAG_REPS=10
    if (( R0 < 12 || BLOCKS < 2 )); then
        EXP_INFORMAL=1
        export EXP_INFORMAL
    fi
    LOCK_ROUNDS=8
    CURVE_PROCS=2; CURVE_BLOCKS=3; CURVE_MAX_S=5; CURVE_EXTRA="--warmup 1 --reps 5"
    SIZES_AA_1T="512,1024"
    SIZES_AA_16T="1024,2048"
    SIZES_V14_SKINNY="4x2048x256,6x4096x512,8x2048x256,16x4096x512"
    SIZES_V14_EPI="256,512,1024,16x4096x512"
    SIZES_V14_HOLD="511,513,1023,1025,1536"
    SIZES_V16_4P4="384,768,1025,1056,1536"
    SIZES_V16_16T="384,768,1023,1025,1056,1536,2560,3840"
    SIZES_V18_PREPACK="8x4096x4096,16x4096x8192,32x4096x4096,512,1024,2048"
    SIZES_V18_LARGE="3840,4096"
    SIZES_CURVE_16T="32,64,128,256,512,1023,1024,1025,2048,3072,4096"
    PAIR_EXTRA="--warmup 2 --reps 6"
    LARGE_EXTRA="--warmup 2 --reps 6"
fi
BATCH=auto

EXP_VARS=(QUICK CORE CCD_4_0 CCD_4_4 CCD_8_8 CONFIDENCE THRESHOLD R0 BLOCKS LOCK_ROUNDS)
exp_begin exp_modern_patch_verify modern_patch_verify "$@"
if [[ -e "$OUT/PATCH_VERIFY_OVERVIEW.md" || -d "$OUT/aa_1T" || -d "$OUT/j3_lock_mt" ]]; then
    die "$OUT already contains prior verification outputs; choose a clean EXP_OUT directory"
fi
exp_require_locked v7 v8 v9 v13
exp_build

# ---- Section 0: Cross-ISA Numerical Verification & A/A Zero-Bias Gate --------------------
log "Section 0: cross-ISA numerical verification & host-ISA baseline guard"
taskset -c "$CCD_8_8" build/verify \
    --impl jit_1t,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
    --threads 16 > "$OUT/verify.log"
SGEMM_JIT_ISA=avx2 taskset -c "$CCD_8_8" build/verify \
    --impl jit_1t,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
    --threads 16 >> "$OUT/verify.log"
SGEMM_JIT_ISA=scalar taskset -c "$CCD_4_0" build/verify \
    --impl jit_1t,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt \
    --sizes 17,65 --threads 4 >> "$OUT/verify.log"
SGEMM_NT_THRESHOLD_BYTES=4096 taskset -c "$CCD_8_8" build/verify \
    --impl omp_prepack_nt --sizes 64,65,256,512 --threads 16 >> "$OUT/verify.log"

python3 - <<'EOF'
import re, subprocess

avx2_allowed = {
    "pack_b_panel_avx2", "pack_b_4panels_avx2", "jit_pack_b_panel_avx2",
    "v17_reduce_splitk_avx2", "v18_reduce_splitk_avx2",
    "apply_openblas_row_avx2", "apply_openblas_epilogue_avx2",
}
avx512_allowed = {
    "v17_reduce_splitk_avx512", "v18_reduce_splitk_avx512", "apply_openblas_row_avx512",
}
objs = [
    "build/CMakeFiles/bench_common.dir/bench/common.c.o",
    "build/CMakeFiles/bench.dir/bench/bench.c.o",
    "build/CMakeFiles/verify.dir/bench/verify.c.o",
    "build/CMakeFiles/sgemm.dir/src/jit_solver.c.o",
    "build/CMakeFiles/sgemm.dir/src/jit_x86.c.o",
    "build/CMakeFiles/sgemm.dir/src/ref_openblas.c.o",
    "build/CMakeFiles/sgemm.dir/src/registry.c.o",
    "build/CMakeFiles/sgemm.dir/src/workspace.c.o",
    "build/CMakeFiles/sgemm.dir/src/v14_jit_1t.c.o",
    "build/CMakeFiles/sgemm.dir/src/v15_jit_ccd.c.o",
    "build/CMakeFiles/sgemm.dir/src/v16_worksteal.c.o",
    "build/CMakeFiles/sgemm.dir/src/v17_brgemm_splitk.c.o",
    "build/CMakeFiles/sgemm.dir/src/v18_prepack_nt.c.o",
]
seg_prefixes = {"26", "2e", "36", "3e", "64", "65", "67"}

for obj in objs:
    out = subprocess.check_output(["objdump", "-d", obj], text=True)
    fn = ""
    for line in out.splitlines():
        if line.endswith(">:") and "<" in line:
            fn = line.split("<", 1)[1].split(">:", 1)[0].split(".", 1)[0]
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        hex_bytes = [b.lower() for b in parts[1].split() if re.fullmatch(r"[0-9a-fA-F]{2}", b)]
        while hex_bytes and hex_bytes[0] in seg_prefixes:
            hex_bytes.pop(0)
        b0 = hex_bytes[0] if hex_bytes else ""
        ins = parts[2].strip()
        mnem = ins.split()[0] if ins else ""
        is_evex = (b0 == "62") or ("%zmm" in ins) or bool(re.search(r"%k[0-7]\b", ins))
        is_vex = (b0 in ("c4", "c5")) or ("%ymm" in ins) or (
            mnem.startswith("v") and mnem not in ("verr", "verw")
        )
        if is_evex and fn not in avx512_allowed:
            raise SystemExit(f"Illegal EVEX/AVX-512 in {obj} function {fn}: {line}")
        if is_vex and fn not in avx2_allowed and fn not in avx512_allowed:
            raise SystemExit(f"Illegal VEX/AVX2 in {obj} function {fn}: {line}")
EOF

log "Section 0b: A/A zero-bias instrument checks (1T & 16T_8p8)"
CPUS=$CORE THREADS=1 SIZES=$SIZES_AA_1T BENCH_EXTRA="$PAIR_EXTRA" THRESHOLD=0.005 DIAG=0 \
    paired_compare aa_1T "jit_1t:A1" "jit_1t:A2"
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_AA_16T BENCH_EXTRA="$PAIR_EXTRA" THRESHOLD=0.005 DIAG=0 \
    paired_compare aa_16T_8p8 "omp_worksteal:A1" "omp_worksteal:A2"

if [[ $QUICK != 1 && $PREFLIGHT_FAILED == 0 ]]; then
    python3 - "$OUT/aa_1T/ci.csv" "$OUT/aa_16T_8p8/ci.csv" <<'EOF'
import csv, sys
for path in sys.argv[1:]:
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        if r.get("verdict") != "equivalent" or abs(float(r["gain"])) > 0.005:
            sys.exit(f"A/A zero-bias gate FAILED in {path}: N={r['N']} gain={float(r['gain'])*100:+.2f}% verdict={r.get('verdict')}")
EOF
fi

# ---- Section 1: J3_lock_mt 8-Round Solver Auto vs Empirical Fixed Winner -----------------
log "Section 1: J3_lock_mt ($LOCK_ROUNDS rounds) — multi-core jit_solver KC=512 vs empirical grid winner"
mkdir -p "$OUT/j3_lock_mt"
python3 - "$OUT/j3_lock_mt" "$LOCK_ROUNDS" "$QUICK" "$CCD_8_8" <<'EOF'
import csv, json, math, os, random, re, statistics, subprocess, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
rounds = int(sys.argv[2])
quick = sys.argv[3] == "1"
ccd_cpus = sys.argv[4]
sizes = "256,512,1024,2048" if quick else "256,512,1024,2048,3072"
rev_sizes = ",".join(reversed(sizes.split(",")))

cands = [
    ("v15_emp", "omp_jit_ccd", "avx512", {"SGEMM_JIT_ISA": "avx512", "SGEMM_JIT_MT_PLAN": "jit-avx512 8x32/16x1536x512 sup6x32<=64"}, "fixed"),
    ("v15_auto", "omp_jit_ccd", "avx512", {"SGEMM_JIT_ISA": "avx512"}, "auto"),
    ("v16_emp", "omp_worksteal", "avx512", {"SGEMM_JIT_ISA": "avx512", "SGEMM_JIT_MT_PLAN": "jit-avx512 8x32/16x1536x512 sup6x32<=64"}, "fixed"),
    ("v16_auto", "omp_worksteal", "avx512", {"SGEMM_JIT_ISA": "avx512"}, "auto"),
    ("v16_avx2_emp", "omp_worksteal", "avx2", {"SGEMM_JIT_ISA": "avx2", "SGEMM_JIT_MT_PLAN": "jit-avx2 6x16/18x1536x512 sup6x16<=64"}, "fixed"),
    ("v16_avx2_auto", "omp_worksteal", "avx2", {"SGEMM_JIT_ISA": "avx2"}, "auto"),
]

scores = {cid: [] for cid, *_ in cands}
obs_params = {}

for r in range(1, rounds + 1):
    order = list(cands)
    random.Random(30400 + r).shuffle(order)
    sz = sizes if (r % 2 == 1) else rev_sizes
    for cid, impl, isa, extra_env, mode_tag in order:
        env = os.environ.copy()
        for k in ("SGEMM_JIT_PLAN", "SGEMM_JIT_MT_PLAN", "SGEMM_JIT_ISA"):
            env.pop(k, None)
        env["OMP_PLACES"] = "cores"
        env["OMP_PROC_BIND"] = "close"
        env.update(extra_env)
        csv_p = out_dir / f"r{r}_{cid}.csv"
        meta_p = out_dir / f"r{r}_{cid}.json"
        cmd = [
            "taskset", "-c", ccd_cpus, "build/bench",
            "--impl", f"{impl}:{cid}", "--design", "rounds",
            "--blocks", "1" if quick else "2",
            "--warmup", "1", "--reps", "2" if quick else "4",
            "--max-seconds", "0.3" if quick else "2.0",
            "--sizes", sz, "--threads", "16",
            "--csv", str(csv_p), "--meta", str(meta_p),
        ]
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        pstr = {c["label"]: c.get("params", "") for c in meta["candidates"]}[cid]
        m = re.search(rf"jit-{isa}\s+(\d+)x(\d+)/(auto\([^)]+\)|\d+)x(\d+)x(\d+)", pstr)
        if not m:
            raise SystemExit(f"J3_lock_mt {cid}: cannot parse params {pstr!r}")
        mr_v, nr_v, mc_tok, nc_v, kc_v = int(m.group(1)), int(m.group(2)), m.group(3), int(m.group(4)), int(m.group(5))
        if mode_tag == "auto":
            if not mc_tok.startswith("auto(") or kc_v != 512 or (nc_v % (8 * nr_v)) != 0:
                raise SystemExit(f"J3_lock_mt {cid}: unexpected auto solver plan {pstr!r}")
        else:
            if mc_tok.startswith("auto(") or kc_v != 512 or nc_v != 1536:
                raise SystemExit(f"J3_lock_mt {cid}: unexpected fixed plan {pstr!r}")
        obs_params[cid] = pstr
        vals = [float(row["gflops"]) for row in csv.DictReader(csv_p.open(encoding="utf-8"))]
        gm = math.exp(sum(math.log(v) for v in vals) / len(vals))
        scores[cid].append(gm)

pairs = [
    ("v15 16T AVX-512", "v15_emp", "v15_auto"),
    ("v16 16T AVX-512", "v16_emp", "v16_auto"),
    ("v16 16T AVX2", "v16_avx2_emp", "v16_avx2_auto"),
]
rows_out = []
md = [
    "## 1. `J3_lock_mt` 多核求解器 `KC=512` 校准后正面对决\n",
    "| 对照组 | 经验网格最优固定参数 | 经验 GeoMean | `jit_solver` 自动选参 | 自动 GeoMean | 配对轮次比中位数 [区间] |",
    "| :--- | :--- | ---: | :--- | ---: | ---: |",
]
for title, emp_id, auto_id in pairs:
    eg = statistics.median(scores[emp_id])
    ag = statistics.median(scores[auto_id])
    ratios = [(a / e - 1.0) * 100.0 for e, a in zip(scores[emp_id], scores[auto_id])]
    med_r = statistics.median(ratios)
    lo_r, hi_r = min(ratios), max(ratios)
    rows_out.append({"pair": title, "emp_params": obs_params[emp_id], "emp_gflops": f"{eg:.2f}",
                     "auto_params": obs_params[auto_id], "auto_gflops": f"{ag:.2f}",
                     "delta_pct": f"{med_r:+.2f}%", "range_pct": f"[{lo_r:+.2f}%, {hi_r:+.2f}%]"})
    md.append(
        f"| `{title}` | `{obs_params[emp_id]}` | {eg:.2f} | `{obs_params[auto_id]}` | "
        f"**{ag:.2f}** | `{med_r:+.2f}% [{lo_r:+.2f}%, {hi_r:+.2f}%]` |"
    )

with (out_dir / "j3_lock_mt_summary.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["pair", "emp_params", "emp_gflops", "auto_params", "auto_gflops", "delta_pct", "range_pct"])
    w.writeheader()
    w.writerows(rows_out)
(out_dir / "j3_lock_mt_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
EOF

# ---- Section 2: v14 Single-Core Skinny, Epilogue & Holdout Confirmations -----------------
log "Section 2: v14 single-core skinny (AVX-512 & AVX2), AVX2 epilogue, and AVX2 holdout"
SGEMM_JIT_ISA=avx512 CPUS=$CORE THREADS=1 SIZES=$SIZES_V14_SKINNY BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare v14_skinny_openblas_vs_v14 openblas jit_1t
SGEMM_JIT_ISA=avx2 CPUS=$CORE THREADS=1 SIZES=$SIZES_V14_SKINNY BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare v14_skinny_avx2_openblas_vs_v14 openblas_avx2 jit_1t
SGEMM_JIT_ISA=avx2 CPUS=$CORE THREADS=1 SIZES=$SIZES_V14_EPI BENCH_EXTRA="$PAIR_EXTRA --epilogue bias_relu" DIAG=0 \
    paired_compare v14_epilogue_avx2_bias_relu openblas_avx2 jit_1t
SGEMM_JIT_ISA=avx2 CPUS=$CORE THREADS=1 SIZES=$SIZES_V14_HOLD BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare v14_hold_avx2_openblas_vs_v14 openblas_avx2 jit_1t

# ---- Section 3: v15 & v16 Multi-Core KC=512 + Barrier Merge Confirmations ----------------
log "Section 3: v15 & v16 multi-core KC=512 + barrier merge (4+4 & 16T AVX-512 / strict AVX2)"
SGEMM_JIT_ISA=avx512 CPUS=$CCD_4_4 THREADS=8 SIZES=$SIZES_V16_4P4 BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare v16_4p4_v15_vs_v16 omp_jit_ccd omp_worksteal
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V16_16T BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare v16_16t_v15_vs_v16 omp_jit_ccd omp_worksteal
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V16_16T BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare_zen_mt v16_16t_openblas_zen_vs_v16 omp_worksteal avx512
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V16_16T BENCH_EXTRA="$PAIR_EXTRA" DIAG=0 \
    paired_compare_zen_mt v16_16t_avx2_zen_vs_v16 omp_worksteal avx2

# ---- Section 4: Full exp17_brgemm_splitk.sh Re-Verification ------------------------------
log "Section 4: running full exp17_brgemm_splitk.sh into $OUT/exp17_full"
EXP_OUT="$OUT/exp17_full" CPUS="$CCD_8_8" THREADS=16 QUICK=$QUICK FORCE=${FORCE:-0} \
    R0=$R0 MAX_SESSIONS=$MAX_SESSIONS BLOCKS=$BLOCKS \
    ./experiments/exp17_brgemm_splitk.sh

# ---- Section 5: v18 Pre-pack L2-Chunked Skinny & N=3840..4096 Online Confirmations -------
log "Section 5: v18 pre-packed B L2-chunked skinny & N=3840..4096 online confirmations"
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V18_PREPACK BENCH_EXTRA="$LARGE_EXTRA" DIAG=0 \
    paired_compare v18_prepack_online_vs_prepacked omp_prepack_nt omp_prepack_nt+prepack:v18_prepack
CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V18_PREPACK BENCH_EXTRA="$LARGE_EXTRA" DIAG=0 \
    paired_compare_zen_mt v18_prepack_openblas_zen_vs_v18 omp_prepack_nt+prepack:v18_prepack avx512
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V18_LARGE BENCH_EXTRA="$LARGE_EXTRA" DIAG=0 \
    paired_compare v18_large_openblas_vs_v18 openblas omp_prepack_nt
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=$SIZES_V18_LARGE BENCH_EXTRA="$LARGE_EXTRA" DIAG=0 \
    paired_compare v18_large_snake_vs_nt omp_prepack_nt+nont:v18_snake omp_prepack_nt:v18_snake_nt
SGEMM_JIT_ISA=avx512 CPUS=$CCD_8_8 THREADS=16 SIZES=4096 BENCH_EXTRA="$LARGE_EXTRA --epilogue beta1" DIAG=0 \
    paired_compare v18_large_beta1_gate_ctrl omp_prepack_nt+nont:v18_beta1_nont omp_prepack_nt:v18_beta1_nt

python3 - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])

beta_metas = sorted((out / "v18_large_beta1_gate_ctrl").glob("meta-*.json"))
if not beta_metas:
    sys.exit("missing meta-*.json in v18_large_beta1_gate_ctrl")
for mp in beta_metas:
    m = json.loads(mp.read_text(encoding="utf-8"))
    if int(m.get("v18_nt_calls", -1)) != 0:
        sys.exit(f"{mp}: Gate-2 violation — beta=1 issued {m.get('v18_nt_calls')} NT calls")
    for b in m.get("batch", []):
        if int(b.get("v18_nt_calls", -1)) != 0:
            sys.exit(f"{mp}: Gate-2 violation on {b}")

nt_metas = sorted((out / "v18_large_snake_vs_nt").glob("meta-*.json"))
if not nt_metas:
    sys.exit("missing meta-*.json in v18_large_snake_vs_nt")
for mp in nt_metas:
    m = json.loads(mp.read_text(encoding="utf-8"))
    by_shape_label = {(str(b["N"]), b["label"]): int(b.get("v18_nt_calls", -1)) for b in m.get("batch", [])}
    if by_shape_label.get(("3840", "v18_snake"), -1) != 0 or by_shape_label.get(("3840", "v18_snake_nt"), -1) != 0:
        sys.exit(f"{mp}: Gate-1 violation — N=3840 (<64 MiB C) issued NT calls: {by_shape_label}")
    if by_shape_label.get(("4096", "v18_snake"), -1) != 0:
        sys.exit(f"{mp}: +nont ablation violation — v18_snake issued NT calls at N=4096: {by_shape_label}")
    if by_shape_label.get(("4096", "v18_snake_nt"), 0) <= 0:
        sys.exit(f"{mp}: expected >0 NT calls for v18_snake_nt at N=4096: {by_shape_label}")
EOF

# ---- Section 6: 16T_8p8 Scaling Curve Refresh & Overview Report --------------------------
log "Section 6: 16T_8p8 modern scaling curve snapshot & PATCH_VERIFY_OVERVIEW.md synthesis"
mkdir -p "$OUT/curve_16t"
rev_c16=$(tr , '\n' <<< "$SIZES_CURVE_16T" | tac | paste -sd, -)
for ((p = 1; p <= CURVE_PROCS; ++p)); do
    sz=$SIZES_CURVE_16T; (( p % 2 == 0 )) && sz=$rev_c16
    # shellcheck disable=SC2086
    OMP_PLACES=cores OMP_PROC_BIND=close SGEMM_JIT_ISA=avx512 OPENBLAS_CORETYPE=Cooperlake \
        taskset -c "$CCD_8_8" build/bench \
        --impl "omp_ccd,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt,omp_prepack_nt+prepack:v18_prepack,openblas:openblas_cooperlake" \
        --design rounds --blocks "$CURVE_BLOCKS" --sizes "$sz" --threads 16 \
        --max-seconds "$CURVE_MAX_S" ${CURVE_EXTRA} --session "pcurve16t-512-p${p}" \
        --raw "$OUT/curve_16t/raw.csv" --csv "$OUT/curve_16t/summary.csv" \
        --meta "$OUT/curve_16t/meta-512-p${p}.json" > "$OUT/curve_16t/bench-512-p${p}.txt"
    # shellcheck disable=SC2086
    OMP_PLACES=cores OMP_PROC_BIND=close OPENBLAS_CORETYPE=Zen \
        taskset -c "$CCD_8_8" build/bench \
        --impl "openblas:openblas_zen" \
        --design rounds --blocks "$CURVE_BLOCKS" --sizes "$sz" --threads 16 \
        --max-seconds "$CURVE_MAX_S" ${CURVE_EXTRA} --session "pcurve16t-zen-p${p}" \
        --raw "$OUT/curve_16t/raw.csv" --csv "$OUT/curve_16t/summary.csv" \
        --meta "$OUT/curve_16t/meta-zen-p${p}.json" > "$OUT/curve_16t/bench-zen-p${p}.txt"
    # shellcheck disable=SC2086
    OMP_PLACES=cores OMP_PROC_BIND=close SGEMM_JIT_ISA=avx2 \
        taskset -c "$CCD_8_8" build/bench \
        --impl "omp_worksteal:omp_worksteal_avx2" \
        --design rounds --blocks "$CURVE_BLOCKS" --sizes "$sz" --threads 16 \
        --max-seconds "$CURVE_MAX_S" ${CURVE_EXTRA} --session "pcurve16t-avx2-p${p}" \
        --raw "$OUT/curve_16t/raw.csv" --csv "$OUT/curve_16t/summary.csv" \
        --meta "$OUT/curve_16t/meta-avx2-p${p}.json" > "$OUT/curve_16t/bench-avx2-p${p}.txt"
done

ORDER_C16="omp_ccd,omp_jit_ccd,omp_worksteal,omp_brgemm_splitk,omp_prepack_nt,v18_prepack,omp_worksteal_avx2,openblas_cooperlake,openblas_zen"
python3 scripts/curve_report.py "$OUT/curve_16t/summary.csv" --order "$ORDER_C16" -o "$OUT/curve_16t/curve_16t.md" >/dev/null

python3 - "$OUT" "$QUICK" "$PREFLIGHT_FAILED" "$R0" <<'EOF'
import csv, sys
from pathlib import Path

out = Path(sys.argv[1])
quick = sys.argv[2] == "1"
forced = int(sys.argv[3]) == 1
r0_procs = int(sys.argv[4])
formal_run = (not quick and not forced and r0_procs >= 12)
min_procs = 12 if (not quick and not forced) else r0_procs

ci_specs = [
    ("aa_1T", out / "aa_1T" / "ci.csv", 1, 1 if quick else 2),
    ("aa_16T_8p8", out / "aa_16T_8p8" / "ci.csv", 16, 1 if quick else 2),
    ("v14_skinny_openblas_vs_v14", out / "v14_skinny_openblas_vs_v14" / "ci.csv", 1, 2 if quick else 4),
    ("v14_skinny_avx2_openblas_vs_v14", out / "v14_skinny_avx2_openblas_vs_v14" / "ci.csv", 1, 2 if quick else 4),
    ("v14_epilogue_avx2_bias_relu", out / "v14_epilogue_avx2_bias_relu" / "ci.csv", 1, 3 if quick else 4),
    ("v14_hold_avx2_openblas_vs_v14", out / "v14_hold_avx2_openblas_vs_v14" / "ci.csv", 1, 2 if quick else 5),
    ("v16_4p4_v15_vs_v16", out / "v16_4p4_v15_vs_v16" / "ci.csv", 8, 2 if quick else 5),
    ("v16_16t_v15_vs_v16", out / "v16_16t_v15_vs_v16" / "ci.csv", 16, 4 if quick else 8),
    ("v16_16t_openblas_zen_vs_v16", out / "v16_16t_openblas_zen_vs_v16" / "ci.csv", 16, 4 if quick else 8),
    ("v16_16t_avx2_zen_vs_v16", out / "v16_16t_avx2_zen_vs_v16" / "ci.csv", 16, 4 if quick else 8),
    ("exp17/skinny_v16_vs_v17", out / "exp17_full" / "skinny_v16_vs_v17" / "ci.csv", 16, 4 if quick else 7),
    ("exp17/skinny_openblas_vs_v17", out / "exp17_full" / "skinny_openblas_vs_v17" / "ci.csv", 16, 4 if quick else 7),
    ("exp17/skinny_openblas_zen_vs_v17", out / "exp17_full" / "skinny_openblas_zen_vs_v17" / "ci.csv", 16, 4 if quick else 7),
    ("exp17/skinny_avx2_zen_vs_v17", out / "exp17_full" / "skinny_avx2_zen_vs_v17" / "ci.csv", 16, 4 if quick else 7),
    ("exp17/square_v16_vs_v17", out / "exp17_full" / "square_v16_vs_v17" / "ci.csv", 16, 2 if quick else 4),
    ("exp17/epi16t_bias_relu_512", out / "exp17_full" / "epi16t_bias_relu_512" / "ci.csv", 16, 2 if quick else 4),
    ("exp17/epi16t_bias_relu_zen", out / "exp17_full" / "epi16t_bias_relu_zen" / "ci.csv", 16, 2 if quick else 4),
    ("v18_prepack_online_vs_prepacked", out / "v18_prepack_online_vs_prepacked" / "ci.csv", 16, 3 if quick else 6),
    ("v18_prepack_openblas_zen_vs_v18", out / "v18_prepack_openblas_zen_vs_v18" / "ci.csv", 16, 3 if quick else 6),
    ("v18_large_openblas_vs_v18", out / "v18_large_openblas_vs_v18" / "ci.csv", 16, 2),
    ("v18_large_snake_vs_nt", out / "v18_large_snake_vs_nt" / "ci.csv", 16, 2),
    ("v18_large_beta1_gate_ctrl", out / "v18_large_beta1_gate_ctrl" / "ci.csv", 16, 1),
]

ci_lookup = {}
ci_rows_md = []
for tag, path, exp_threads, exp_nrows in ci_specs:
    if not path.exists():
        sys.exit(f"missing expected CI table: {path}")
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    if len(rows) != exp_nrows:
        sys.exit(f"{path}: expected {exp_nrows} rows, got {len(rows)}")
    for r in rows:
        procs = int(r["processes"])
        dropped = int(r["dropped"])
        thr = int(r["threads"])
        if thr != exp_threads:
            sys.exit(f"{path} N={r['N']}: threads={thr} != expected {exp_threads}")
        if procs < min_procs:
            sys.exit(f"{path} N={r['N']}: processes={procs} < {min_procs}")
        if formal_run and dropped != 0:
            sys.exit(f"{path} N={r['N']}: formal run has dropped={dropped} != 0")
        ci_lookup[(tag, r["N"])] = r
        g = float(r["gain"]) * 100.0
        lo = float(r["gain_lo"]) * 100.0
        hi = float(r["gain_hi"]) * 100.0
        ci_rows_md.append(
            f"| `{tag}` | `{r['base']} -> {r['new']}` | `{r['N']}` | {r['threads']} | "
            f"{procs} | {dropped} | {float(r['speedup']):.5f} | "
            f"`{g:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]` | `{r['verdict']}` |"
        )

target_checks = [
    ("v14 AVX2 瘦长矩阵 `8x2048x256`", "v14_skinny_avx2_openblas_vs_v14", "8x2048x256", "`-14.74%` (`inferior` vs `openblas_avx2`)"),
    ("v14 AVX2 瘦长矩阵 `16x4096x512`", "v14_skinny_avx2_openblas_vs_v14", "16x4096x512", "`-7.98%` (`inferior` vs `openblas_avx2`)"),
    ("v16 16T 短任务屏障合并 `N=384`", "v16_16t_v15_vs_v16", "384", "`-2.21%` (`inferior` vs `v15`)"),
    ("v17 16T `Column-SUP(kc=256)` `16x4096x8192`", "exp17/skinny_v16_vs_v17", "16x4096x8192", "`+84.08%` (`kc_sup=32` 旧基线)"),
    ("v17 16T `M=32` 路由夹层 `32x1024x4096`", "exp17/skinny_v16_vs_v17", "32x1024x4096", "`-20.44%` (`inferior` vs `v16`)"),
    ("v17 16T 中等方阵 `N=1536`", "exp17/square_v16_vs_v17", "1536", "`-6.30%` (`inferior` vs `v16`)"),
    ("v18 16T 预打包 L2 分段 `16x4096x8192`", "v18_prepack_online_vs_prepacked", "16x4096x8192", "`-6.95%` (`inferior` vs online)"),
    ("v18 16T 大方阵 `N=3840` vs `OpenBLAS`", "v18_large_openblas_vs_v18", "3840", "`-3.57%` (`inferior` vs `OpenBLAS`)"),
]

target_md = [
    "## 0. 历史回归与定点补强目标核对表\n",
    "| 补强项 | 旧正式运行 (`20261212-074532`) | 本轮加速比 `S` | 本轮增益 `g` [95% CI] | 本轮判定 |",
    "| :--- | :--- | ---: | :--- | :--- |",
]
for label, tag, sh, old_str in target_checks:
    r = ci_lookup.get((tag, sh))
    if not r:
        continue
    g = float(r["gain"]) * 100.0
    lo = float(r["gain_lo"]) * 100.0
    hi = float(r["gain_hi"]) * 100.0
    target_md.append(
        f"| {label} | {old_str} | **{float(r['speedup']):.4f}x** | "
        f"`{g:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]` | `{r['verdict']}` |"
    )

grade = "QUICK SMOKE" if quick else ("FORCED UNLOCKED" if forced else ("INFORMAL UNDER-SAMPLED" if not formal_run else "FORMAL LOCKED"))
md = [
    f"# 现代后端定点参数与路由补强增量验证总览（`{out.name}`）\n",
    f"- 输出目录：`{out}`",
    f"- 运行等级：`{grade}`（进程数门禁 `min_procs={min_procs}`，总 CI 行数 `{len(ci_rows_md)}`）\n",
    "\n".join(target_md),
    "\n" + (out / "j3_lock_mt" / "j3_lock_mt_summary.md").read_text(encoding="utf-8").strip(),
    "\n## 2. 全套 Tier 2 配对置信区间总表（22 组 `ci.csv`）\n",
    "| 对照组 | `base -> new` | 形状/尺寸 `N` | 线程 | 进程数 | 丢弃块 | 加速比 `S` | 增益 `g` [95% CI] | 判定 |",
    "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    *ci_rows_md,
    "\n" + (out / "exp17_full" / "exp17_summary.md").read_text(encoding="utf-8").strip(),
    "\n## 3. 16 核全后端规模曲线快照（`KC=512` 校准后）\n",
    (out / "curve_16t" / "curve_16t.md").read_text(encoding="utf-8").strip() + "\n",
]

(out / "PATCH_VERIFY_OVERVIEW.md").write_text("\n".join(md), encoding="utf-8")
print(f"Wrote {out / 'PATCH_VERIFY_OVERVIEW.md'} ({len(ci_rows_md)} CI rows)")
EOF

log "exp_modern_patch_verify finished cleanly -> $OUT/PATCH_VERIFY_OVERVIEW.md"
