#!/usr/bin/env bash
# Single-core ablation S2 (docs/MODERN_JIT_AND_MT_PLAN.md §4.2):
#   Compare standard 4 KiB base-page persistent workspace vs 2 MiB-aligned MADV_HUGEPAGE
#   workspace (-DSGEMM_WS_HUGEPAGE=1 on src/workspace.c) on deep-KC single-core kernels
#   v8 ("avx512_params_tuned", KC=768) and v5 ("avx2_unroll", KC=1024) across N in {1024, 1536, 2048}.
#   Verifies actual THP backing via /proc/PID/smaps AnonHugePages and profiles G1,G8 (L1/L2 DTLB).
#
# Usage:
#   scripts/measure.sh ./experiments/exp_s2_hugepage_ws.sh
#   QUICK=1 FORCE=1 ./experiments/exp_s2_hugepage_ws.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

CORE=${CORE:-2}
QUICK=${QUICK:-0}
KERNELS=${KERNELS:-avx512_params_tuned,avx2_unroll}
PMU_GROUPS=${PMU_GROUPS:-G1,G8}

if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-1024}
    PROCESSES=${PROCESSES:-2}
    BLOCKS=${BLOCKS:-1}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 0.5}
else
    SIZES=${SIZES:-1024,1536,2048}
    PROCESSES=${PROCESSES:-12}
    BLOCKS=${BLOCKS:-2}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 2 --reps 10}
    PROFILE_BENCH_ARGS=${PROFILE_BENCH_ARGS:---blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 5}
fi

EXP_VARS=(CORE QUICK KERNELS SIZES PROCESSES BLOCKS PMU_GROUPS BENCH_EXTRA PROFILE_BENCH_ARGS)
exp_begin exp_s2_hugepage_ws s2_hugepage_ws "$@"

thp_sysfs=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo "unknown")
log "system THP policy: $thp_sysfs"
echo "transparent_hugepage/enabled: $thp_sysfs" > "$OUT/thp_status.txt"

declare -A WS_DIR=()
for mode in 4k 2m; do
    dir="build/s2-${mode}-$$"
    EXP_TMP+=("$dir")
    WS_DIR[$mode]=$dir
    if [[ $mode == 2m ]]; then
        tune_args=(-DSGEMM_TUNE_SRC=src/workspace.c -DSGEMM_TUNE_DEFS=-DSGEMM_WS_HUGEPAGE=1)
    else
        tune_args=(-DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS=)
    fi
    log "building workspace=$mode in $dir"
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= "${tune_args[@]}" &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-s2.log" 2>&1; then
        tail -30 "$OUT/build-s2.log"
        exit 1
    fi
    [[ ! -f "$OUT/provenance.txt" ]] && exp_provenance "$OUT/provenance.txt" "$dir"
    echo "ws_${mode}: bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" >> "$OUT/provenance.txt"
    taskset -c "$CORE" "$dir/verify" --impl "$KERNELS" --sizes 65,513 --threads 1 >> "$OUT/verify.log"
done

# Probe /proc/PID/smaps anonymous >=2 MiB workspace VMAs for each kernel in $KERNELS on the 2m binary.
python3 - "${WS_DIR[2m]}/bench" "$CORE" "$KERNELS" "$EXP_INFORMAL" "${ALLOW_NO_THP:-0}" "$OUT/thp_status.txt" <<'EOF'
import re, subprocess, sys, time
from pathlib import Path

bench, core, kernels_csv = sys.argv[1], sys.argv[2], sys.argv[3]
exp_informal, allow_no_thp = int(sys.argv[4]), int(sys.argv[5])
out_file = Path(sys.argv[6])
hdr_re = re.compile(r"^[0-9a-f]+-[0-9a-f]+\s+rw-p\s+[0-9a-f]+\s+00:00\s+0\s*$")

all_verified = True
for kname in [k for k in kernels_csv.split(",") if k]:
    proc = subprocess.Popen(
        ["taskset", "-c", core, bench, "--impl", kname, "--sizes", "2048",
         "--warmup", "2", "--reps", "30", "--pmu", "off"],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True
    )
    max_ws_vma_hp_kb = 0
    max_rollup_hp_kb = 0
    smaps = Path(f"/proc/{proc.pid}/smaps")
    for _ in range(60):
        if proc.poll() is not None:
            break
        if smaps.exists():
            txt = smaps.read_text(errors="ignore")
            cur_anon = False
            cur_size = 0
            cur_hp = 0
            cur_hg = False
            total_hp = 0
            for line in txt.splitlines() + ["0000-0000 r--p 00000000 00:00 0"]:
                if re.match(r"^[0-9a-f]+-[0-9a-f]+\s+\S+\s+", line):
                    if cur_anon and cur_size >= 2048 and cur_hg:
                        if cur_hp > max_ws_vma_hp_kb:
                            max_ws_vma_hp_kb = cur_hp
                    cur_anon = bool(hdr_re.match(line))
                    cur_size = 0
                    cur_hp = 0
                    cur_hg = False
                elif line.startswith("Size:"):
                    cur_size = int(line.split()[1])
                elif line.startswith("AnonHugePages:"):
                    v = int(line.split()[1])
                    cur_hp = v
                    total_hp += v
                elif line.startswith("VmFlags:") and "hg" in line.split():
                    cur_hg = True
            if total_hp > max_rollup_hp_kb:
                max_rollup_hp_kb = total_hp
        time.sleep(0.02)
    _, err_txt = proc.communicate()
    if proc.returncode != 0:
        sys.exit(f"2M THP probe bench ({kname}) failed with rc={proc.returncode}: {err_txt.strip()}")
    verified = "yes" if max_ws_vma_hp_kb >= 2048 else "no_thp_backing"
    if verified != "yes":
        all_verified = False
    with out_file.open("a") as f:
        f.write(f"{kname}_ws_vma_hg_AnonHugePages_kB: {max_ws_vma_hp_kb}\n")
        f.write(f"{kname}_total_AnonHugePages_kB: {max_rollup_hp_kb}\n")
        f.write(f"{kname}_thp_verified: {verified}\n")
    print(f"2M workspace VMA ({kname}, VmFlags hg) max AnonHugePages = {max_ws_vma_hp_kb} kB (verified={verified})")

if not all_verified and exp_informal == 0 and allow_no_thp == 0:
    sys.exit("error: formal S2 run requires active 2 MiB THP backing on workspace VMA (or set ALLOW_NO_THP=1)")
EOF

mkdir -p "$OUT/timing"
reversed=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
IFS=, read -ra kern_list <<< "$KERNELS"

for ((p = 1; p <= PROCESSES; ++p)); do
    if (( p % 2 )); then sz=$SIZES; modes=(4k 2m); else sz=$reversed; modes=(2m 4k); fi
    for kname in "${kern_list[@]}"; do
        for mode in "${modes[@]}"; do
            tag="${kname}_${mode}"
            # shellcheck disable=SC2086
            taskset -c "$CORE" "${WS_DIR[$mode]}/bench" --impl "${kname}:${tag}" --design rounds \
                --blocks "$BLOCKS" --sizes "$sz" --threads 1 ${BENCH_EXTRA:-} \
                --session "s2-p${p}-${tag}" --raw "$OUT/timing/raw.csv" \
                --csv "$OUT/timing/summary.csv" --meta "$OUT/timing/meta-p${p}-${tag}.json" \
                > "$OUT/timing/bench-p${p}-${tag}.txt"
        done
    done
done

for kname in "${kern_list[@]}"; do
    for mode in 4k 2m; do
        tag="${kname}_${mode}"
        python3 scripts/profile.py "$kname" --label "$tag" --bench "${WS_DIR[$mode]}/bench" \
            --out "$OUT/profile_${tag}" --core "$CORE" --sizes "$SIZES" --groups "$PMU_GROUPS" \
            --bench-args "$PROFILE_BENCH_ARGS"
    done
done

python3 - "$OUT" "$SIZES" "$KERNELS" "$PROCESSES" <<'EOF'
import csv, math, re, statistics, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from tier2_ci import t_ppf

out = Path(sys.argv[1])
sizes = [s for s in sys.argv[2].split(",") if s]
kernels = [k for k in sys.argv[3].split(",") if k]
n_proc = int(sys.argv[4])
if n_proc < 2:
    sys.exit(f"S2 paired analysis requires PROCESSES >= 2 (got {n_proc})")

rows = list(csv.DictReader(open(out / "timing" / "summary.csv", newline="")))
if not rows or "session_id" not in rows[0]:
    sys.exit("S2 timing/summary.csv missing required 'session_id' column")
gf = {}
by_proc = {}
sess_re = re.compile(r"^s2-p(\d+)-")
for r in rows:
    val = float(r["gflops"])
    if not math.isfinite(val) or val <= 0.0:
        sys.exit(f"S2 non-positive/non-finite gflops in row: {r}")
    gf.setdefault((r["label"], r["N"]), []).append(val)
    m = sess_re.match(r["session_id"])
    if not m:
        sys.exit(f"S2 unexpected session_id {r['session_id']!r}")
    key = (int(m.group(1)), r["label"], r["N"])
    if key in by_proc:
        sys.exit(f"S2 duplicate summary row for {key}")
    by_proc[key] = val

pmu = {}
for k in kernels:
    for m in ("4k", "2m"):
        tag = f"{k}_{m}"
        for r in csv.DictReader(open(out / f"profile_{tag}" / "metrics.csv", newline="")):
            for n in sizes:
                col = f"N{n}"
                if col in r and r[col]:
                    pmu[(tag, n, r["metric"])] = float(r[col])

def paired_stats(k, n):
    deltas = []
    for p in range(1, n_proc + 1):
        k4 = (p, f"{k}_4k", n)
        k2 = (p, f"{k}_2m", n)
        if k4 not in by_proc or k2 not in by_proc:
            sys.exit(f"S2 missing paired process {p} for kernel={k} N={n}")
        deltas.append(math.log(by_proc[k2] / by_proc[k4]))
    mean_d = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    tq = t_ppf(0.975, len(deltas) - 1)
    hw = tq * sd / math.sqrt(len(deltas))
    return 100.0 * math.expm1(mean_d), 100.0 * math.expm1(mean_d - hw), 100.0 * math.expm1(mean_d + hw)

csv_out = out / "s2_summary.csv"
md = [
    "# 单核实验 S2：`4 KiB` 基页 vs `2 MiB` 透明大页工作区（`MADV_HUGEPAGE`）DTLB 配对对照\n",
    f"- THP 状态：`{(out / 'thp_status.txt').read_text().strip().replace(chr(10), ' | ')}`\n",
    "| 内核 | 尺寸 N | 页模式 | 中位 GFLOPS | 配对 2M/4K 增益 (95% CI) | IPC | L1 DTLB 未命中 (/千周期) | L2 DTLB 未命中 (/千周期) |",
    "| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
]
with open(csv_out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kernel", "N", "ws_mode", "median_gflops", "paired_gain_vs_4k_pct",
                "paired_ci_lo_pct", "paired_ci_hi_pct", "ipc", "dtlb1_pkc", "dtlb2_pkc"])
    for k in kernels:
        for n in sizes:
            pg, plo, phi = paired_stats(k, n)
            for m in ("4k", "2m"):
                tag = f"{k}_{m}"
                med = statistics.median(gf.get((tag, n), [float("nan")]))
                ipc = pmu.get((tag, n, "ipc"), float("nan"))
                d1 = pmu.get((tag, n, "dtlb1"), float("nan"))
                d2 = pmu.get((tag, n, "dtlb2"), float("nan"))
                if m == "4k":
                    w.writerow([k, n, m, f"{med:.4f}", "+0.000", "+0.000", "+0.000",
                                f"{ipc:.4f}", f"{d1:.4f}", f"{d2:.4f}"])
                    md.append(f"| `{k}` | {n} | `{m}` | {med:.2f} | 基线 | {ipc:.2f} | {d1:.3f} | {d2:.4f} |")
                else:
                    w.writerow([k, n, m, f"{med:.4f}", f"{pg:+.3f}", f"{plo:+.3f}", f"{phi:+.3f}",
                                f"{ipc:.4f}", f"{d1:.4f}", f"{d2:.4f}"])
                    md.append(f"| `{k}` | {n} | `{m}` | {med:.2f} | `{pg:+.2f}% [{plo:+.2f}%, {phi:+.2f}%]` | "
                              f"{ipc:.2f} | {d1:.3f} | {d2:.4f} |")

txt = "\n".join(md) + "\n"
(out / "s2_summary.md").write_text(txt)
print("\n" + txt)
EOF
