#!/usr/bin/env python3
"""Bottleneck profile of one implementation (docs/EXPERIMENT_PLAN.md §4); run through
experiments/profile.sh.

For every size and event group, one `perf stat` run of build/bench with its own PMU off, so
the group has the counters to itself. A group is at most 5 counter slots: Zen 4 has 6 general
counters, the NMI watchdog holds one while it is on, and fp_ret_sse_avx_ops.all is a merged
event that takes two. perf counts the whole process, so the timed share of the run (coverage)
is reported next to the metrics; user mode only (:u, perf_event_paranoid = 2).
"""
import argparse
import csv
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

GROUPS = {
    "G1": ["cycles", "instructions", "fp_ret_sse_avx_ops.all", "ex_ret_ops"],
    "G2": ["cycles", "de_src_op_disp.all", "ex_ret_ops",
           "de_no_dispatch_per_slot.no_ops_from_frontend", "de_no_dispatch_per_slot.backend_stalls"],
    "G3": ["cycles", "ex_no_retire.load_not_complete", "ex_no_retire.not_complete",
           "ex_ret_brn_misp", "de_dis_dispatch_token_stalls1.store_queue_rsrc_stall"],
    "G4": ["cycles", "de_dis_dispatch_token_stalls2.retire_token_stall",
           "de_dis_dispatch_token_stalls1.load_queue_rsrc_stall",
           "de_dis_dispatch_token_stalls1.fp_sch_rsrc_stall",
           "de_dis_dispatch_token_stalls1.fp_reg_file_rsrc_stall"],
    # G5-G7 need no cycles: every metric is a ratio of counts from the same run.
    "G5": ["ls_dispatch.ld_dispatch", "ls_dmnd_fills_from_sys.all", "ls_dmnd_fills_from_sys.local_l2",
           "ls_dmnd_fills_from_sys.local_ccx", "ls_dmnd_fills_from_sys.dram_io_near"],
    "G6": ["ls_dispatch.ld_dispatch", "ls_any_fills_from_sys.all", "ls_any_fills_from_sys.local_l2",
           "ls_any_fills_from_sys.local_ccx", "ls_any_fills_from_sys.dram_io_all"],
    "G7": ["l2_cache_req_stat.dc_access_in_l2", "l2_cache_req_stat.dc_hit_in_l2", "l2_pf_hit_l2.all",
           "l2_pf_miss_l2_hit_l3.all", "l2_pf_miss_l2_l3.all"],
    "G8": ["cycles", "ls_l1_d_tlb_miss.all", "ls_l1_d_tlb_miss.all_l2_miss", "ls_hw_pf_dc_fills.all",
           "ls_sw_pf_dc_fills.all"],
}
PEAK = 32.0   # FP32 FLOP/cycle per Zen 4 core (2 x 256-bit FMA)
SLOTS = 6     # dispatch slots per cycle
WARMUP_CALLS = 1  # --warmup 1 --batch 1: one untimed call before the timed ones

def pct(num, den):
    return 100 * num / den if den else math.nan


# (group, key, label, unit, function of that group's counts). Ratios use counts of one run.
# L1d rates use load instructions as the denominator: perf's generic L1-dcache-loads (PMCx040)
# counts loads and stores together with a width-dependent unit (0.90-1.42 x loads+stores on
# three kernels), so it is not used. L3 hit rates are seen from this core (fills that missed
# L2 and came from the local CCX's L3 or another L2 in it); the L3's own counters (amd_l3)
# need root and count the whole CCD.
METRICS = [
    ("G1", "ipc", "IPC", "", lambda c: c["instructions"] / c["cycles"]),
    ("G1", "fpops_cyc", "FP 操作/周期（计数器，按执行的通道计）", "",
     lambda c: c["fp_ret_sse_avx_ops.all"] / c["cycles"]),
    ("G2", "retiring", "退休", "% 槽", lambda c: 100 * c["ex_ret_ops"] / (SLOTS * c["cycles"])),
    ("G2", "bad_spec", "错误推测", "% 槽",
     lambda c: 100 * max(0, c["de_src_op_disp.all"] - c["ex_ret_ops"]) / (SLOTS * c["cycles"])),
    ("G2", "frontend", "前端受限", "% 槽",
     lambda c: 100 * c["de_no_dispatch_per_slot.no_ops_from_frontend"] / (SLOTS * c["cycles"])),
    ("G2", "backend", "后端受限", "% 槽",
     lambda c: 100 * c["de_no_dispatch_per_slot.backend_stalls"] / (SLOTS * c["cycles"])),
    ("G3", "mem_share", "后端中访存占比（load_not_complete / not_complete）", "%",
     lambda c: 100 * c["ex_no_retire.load_not_complete"] / c["ex_no_retire.not_complete"]
     if c["ex_no_retire.not_complete"] else math.nan),
    ("G3", "brn_misp", "分支误预测", "/千周期", lambda c: 1e3 * c["ex_ret_brn_misp"] / c["cycles"]),
    ("G3", "sq_full", "存储队列满", "% 周期",
     lambda c: 100 * c["de_dis_dispatch_token_stalls1.store_queue_rsrc_stall"] / c["cycles"]),
    ("G4", "rob_full", "ROB 满", "% 周期",
     lambda c: 100 * c["de_dis_dispatch_token_stalls2.retire_token_stall"] / c["cycles"]),
    ("G4", "lq_full", "加载队列满", "% 周期",
     lambda c: 100 * c["de_dis_dispatch_token_stalls1.load_queue_rsrc_stall"] / c["cycles"]),
    ("G4", "fpsch_full", "FP 调度器满", "% 周期",
     lambda c: 100 * c["de_dis_dispatch_token_stalls1.fp_sch_rsrc_stall"] / c["cycles"]),
    ("G4", "fprf_full", "FP 寄存器堆满", "% 周期",
     lambda c: 100 * c["de_dis_dispatch_token_stalls1.fp_reg_file_rsrc_stall"] / c["cycles"]),
    ("G5", "l1_dmnd_miss", "L1d 需求未命中率（需求填充 / 加载）", "%",
     lambda c: pct(c["ls_dmnd_fills_from_sys.all"], c["ls_dispatch.ld_dispatch"])),
    ("G5", "dmnd_l2", "需求填充来自 L2", "%",
     lambda c: pct(c["ls_dmnd_fills_from_sys.local_l2"], c["ls_dmnd_fills_from_sys.all"])),
    ("G5", "dmnd_l3", "需求填充来自 L3（本 CCX）", "%",
     lambda c: pct(c["ls_dmnd_fills_from_sys.local_ccx"], c["ls_dmnd_fills_from_sys.all"])),
    ("G5", "dmnd_dram", "需求填充来自 DRAM", "%",
     lambda c: pct(c["ls_dmnd_fills_from_sys.dram_io_near"], c["ls_dmnd_fills_from_sys.all"])),
    ("G5", "dmnd_l3_hit", "L3 命中率（需求：L2 未命中的填充中由本 CCX L3 供给）", "%",
     lambda c: pct(c["ls_dmnd_fills_from_sys.local_ccx"],
                   c["ls_dmnd_fills_from_sys.all"] - c["ls_dmnd_fills_from_sys.local_l2"])),
    ("G6", "l1_any_miss", "L1d 全部填充率（含硬件预取，填充 / 加载）", "%",
     lambda c: pct(c["ls_any_fills_from_sys.all"], c["ls_dispatch.ld_dispatch"])),
    ("G6", "any_l2", "全部填充来自 L2", "%",
     lambda c: pct(c["ls_any_fills_from_sys.local_l2"], c["ls_any_fills_from_sys.all"])),
    ("G6", "any_l3", "全部填充来自 L3（本 CCX）", "%",
     lambda c: pct(c["ls_any_fills_from_sys.local_ccx"], c["ls_any_fills_from_sys.all"])),
    ("G6", "any_dram", "全部填充来自 DRAM", "%",
     lambda c: pct(c["ls_any_fills_from_sys.dram_io_all"], c["ls_any_fills_from_sys.all"])),
    ("G6", "any_l3_hit", "L3 命中率（全部填充：L2 未命中的填充中由本 CCX L3 供给）", "%",
     lambda c: pct(c["ls_any_fills_from_sys.local_ccx"],
                   c["ls_any_fills_from_sys.all"] - c["ls_any_fills_from_sys.local_l2"])),
    ("G7", "l2_dmnd_hit", "L2 命中率（L1d 请求，不含 L2 预取）", "%",
     lambda c: pct(c["l2_cache_req_stat.dc_hit_in_l2"], c["l2_cache_req_stat.dc_access_in_l2"])),
    ("G7", "l2pf_hit_l2", "L2 预取命中 L2", "%",
     lambda c: pct(c["l2_pf_hit_l2.all"], c["l2_pf_hit_l2.all"] + c["l2_pf_miss_l2_hit_l3.all"]
                   + c["l2_pf_miss_l2_l3.all"])),
    ("G7", "l2pf_l3_hit", "L3 命中率（L2 预取未命中 L2 时）", "%",
     lambda c: pct(c["l2_pf_miss_l2_hit_l3.all"],
                   c["l2_pf_miss_l2_hit_l3.all"] + c["l2_pf_miss_l2_l3.all"])),
    ("G8", "dtlb1", "L1 DTLB 未命中", "/千周期", lambda c: 1e3 * c["ls_l1_d_tlb_miss.all"] / c["cycles"]),
    ("G8", "dtlb2", "L2 DTLB 未命中（页表遍历）", "/千周期",
     lambda c: 1e3 * c["ls_l1_d_tlb_miss.all_l2_miss"] / c["cycles"]),
    ("G8", "hwpf", "硬件预取填充 L1d", "/千周期", lambda c: 1e3 * c["ls_hw_pf_dc_fills.all"] / c["cycles"]),
    ("G8", "swpf", "软件预取填充 L1d", "/千周期", lambda c: 1e3 * c["ls_sw_pf_dc_fills.all"] / c["cycles"]),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_perf(path):
    """perf stat -x, lines: value, unit, event, run time, % running, ... -> {event: (value, %)}."""
    out = {}
    for line in Path(path).read_text().splitlines():
        f = line.split(",")
        if len(f) < 5 or line.startswith("#"):
            continue
        ev = f[2].removesuffix(":u")
        try:
            out[ev] = (float(f[0]), float(f[4]))
        except ValueError:          # <not counted>, <not supported>
            out[ev] = (math.nan, 0.0)
    return out


def timed_seconds(raw):
    rows = list(csv.DictReader(open(raw, newline="")))
    return sum(int(r["wall_ns"]) for r in rows) / 1e9


def freq_khz(out, core):
    """The core's locked frequency: from profile-meta.json, else env-start.txt, else sysfs."""
    meta = out / "profile-meta.json"
    if meta.exists():
        return json.loads(meta.read_text())["freq_khz"]
    policy = Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq").resolve().name
    for env in (out / "env-start.txt", out.parent / "env-start.txt"):
        if env.exists():
            for line in env.read_text().splitlines():
                f = line.split()
                if f and f[0] == policy:
                    return int(f[3])    # policy governor min max cur
    return int(Path(f"/sys/devices/system/cpu/cpu{core}/cpufreq/scaling_max_freq").read_text())


def measure(a, out, sizes, groups):
    (out / "perf").mkdir(parents=True, exist_ok=True)
    run_env = os.environ.copy()
    frozen_plan = run_env.get("SGEMM_JIT_PLAN", "")
    if a.impl == "jit_1t" and not frozen_plan:
        # Solve the JIT plan once outside perf stat so all (N, group) processes profile the exact
        # same microkernel shape with zero micro-calibration FLOPs polluting hardware counters.
        probe_csv = out / "perf" / "jit-plan.csv"
        probe_csv.unlink(missing_ok=True)
        probe_cmd = ["taskset", "-c", a.core, a.bench, "--impl", a.impl, "--sizes", "64",
                     "--threads", "1", "--warmup", "0", "--reps", "1", "--pmu", "off",
                     "--csv", str(probe_csv)]
        with open(out / "bench.log", "a") as f:
            f.write("\n### jit_1t pre-calibration probe\n")
            f.flush()
            if subprocess.run(probe_cmd, stdout=f, stderr=f, env=run_env).returncode != 0:
                sys.exit(f"jit_1t pre-probe failed (see {out}/bench.log)")
        prow = next(csv.DictReader(open(probe_csv, newline="")))
        frozen_plan = prow["params"]
        run_env["SGEMM_JIT_PLAN"] = frozen_plan
        log(f"jit_1t plan frozen for PMU runs: {frozen_plan}")

    (out / "profile-meta.json").write_text(json.dumps(
        {"impl": a.impl, "label": a.label, "core": a.core, "sizes": sizes, "groups": groups,
         "bench_args": a.bench_args, "freq_khz": freq_khz(out, a.core),
         **({"frozen_jit_plan": frozen_plan} if frozen_plan else {})}, indent=1))
    cov = csv.writer(open(out / "coverage.csv", "w", newline=""))
    cov.writerow(["N", "group", "timed_s", "elapsed_s"])
    bad = []
    seen_params = None
    for n in sizes:
        for g in groups:
            tag = f"N{n}-{g}"
            p = out / "perf" / tag
            cmd = ["perf", "stat", "-x,", "-o", f"{p}.txt", "-e", "{" + ",".join(GROUPS[g]) + "}:u",
                   "--", "taskset", "-c", a.core, a.bench, "--impl", a.impl, "--sizes", n,
                   "--threads", "1", "--pmu", "off", *a.bench_args.split(),
                   "--raw", f"{p}-raw.csv", "--csv", f"{p}.csv"]
            t0 = time.monotonic()
            perf_timeout = int(os.environ.get("PERF_TIMEOUT_S", "240"))
            with open(out / "bench.log", "a") as f:
                f.write(f"\n### {tag}\n")
                f.flush()
                try:
                    rc = subprocess.run(cmd, stdout=f, stderr=f, env=run_env, timeout=perf_timeout).returncode
                except subprocess.TimeoutExpired:
                    sys.exit(f"{tag}: perf/bench timed out after {perf_timeout}s (see {out}/bench.log)")
            elapsed = time.monotonic() - t0
            if rc != 0:
                sys.exit(f"{tag}: perf/bench exit {rc} (see {out}/bench.log)")
            c = parse_perf(f"{p}.txt")
            for ev in GROUPS[g]:
                if ev not in c or c[ev][1] < 100.0:
                    bad.append(f"{tag} {ev}: {c.get(ev, ('missing', 0))}")
            timed = timed_seconds(f"{p}-raw.csv")
            cov.writerow([n, g, f"{timed:.6f}", f"{elapsed:.6f}"])
            row = next(csv.DictReader(open(f"{p}.csv", newline="")))
            if seen_params is None:
                seen_params = row["params"]
            elif row["params"] != seen_params:
                sys.exit(f"{tag}: params changed mid-profile ({row['params']!r} vs {seen_params!r})")
            log(f"{tag}: {float(row['gflops']):.2f} GFLOPS, coverage {timed / elapsed:.1%}")
    if bad:
        sys.exit("counters not scheduled for the whole run (multiplexed or not counted):\n  " +
                 "\n  ".join(bad))


def coverage_of(out):
    """(N, group) -> timed share of the process, from coverage.csv or the run.log lines."""
    if (out / "coverage.csv").exists():
        return {(r["N"], r["group"]): float(r["timed_s"]) / float(r["elapsed_s"])
                for r in csv.DictReader(open(out / "coverage.csv", newline=""))}
    found = re.findall(r"N(\d+)-(G\d): [\d.]+ GFLOPS, coverage ([\d.]+)%", (out / "run.log").read_text())
    return {(n, g): float(x) / 100 for n, g, x in found}


def report(a, out, sizes, groups):
    khz = freq_khz(out, a.core)
    counts, params, extra = {}, None, {}
    for n in sizes:
        for g in groups:
            counts[(n, g)] = {ev: v for ev, (v, _) in parse_perf(out / "perf" / f"N{n}-{g}.txt").items()}
            prow = next(csv.DictReader(open(out / "perf" / f"N{n}-{g}.csv", newline="")))
            if params is None:
                params = prow["params"]
            elif prow["params"] != params:
                sys.exit(f"N{n}-{g}: inconsistent params ({prow['params']!r} vs {params!r})")
        if "G1" in groups:
            p = out / "perf" / f"N{n}-G1"
            row = next(csv.DictReader(open(f"{p}.csv", newline="")))
            useful = float(row["gflops"]) * 1e9 / (khz * 1e3)      # FLOP per cycle at the locked clock
            raw = list(csv.DictReader(open(f"{p}-raw.csv", newline="")))
            calls = sum(int(r["K"]) for r in raw) + WARMUP_CALLS
            fp = counts[(n, "G1")]["fp_ret_sse_avx_ops.all"]
            extra[n] = (useful, 100 * useful / PEAK, 100 * 2 * int(n) ** 3 * calls / fp if fp else math.nan)
    rows = []
    for g, key, label, unit, fn in METRICS:
        if g not in groups:
            continue
        vals = {}
        for n in sizes:
            try:
                vals[n] = fn(counts[(n, g)])
            except (KeyError, ZeroDivisionError):
                vals[n] = math.nan
        rows.append((g, key, label, unit, vals))
        if key == "ipc" and extra:
            rows += [
                ("G1", "flop_cyc", "有效 FLOP/周期（计时：2N³ ÷ 中位耗时 ÷ 锁定频率）", "",
                 {n: extra[n][0] for n in sizes}),
                ("G1", "peak", "有效占峰值（32 FLOP/周期）", "%", {n: extra[n][1] for n in sizes}),
            ]
        if key == "fpops_cyc" and extra:
            rows.append(("G1", "lane_use", "FP 通道利用率（有效 FLOP ÷ 计数的 FP 操作）", "%",
                         {n: extra[n][2] for n in sizes}))
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "label", "unit"] + [f"N{n}" for n in sizes])
        for g, key, label, unit, vals in rows:
            w.writerow([g, key, label, unit] + [f"{vals[n]:.6g}" for n in sizes])
    label = a.label or a.impl
    coverage = coverage_of(out)
    cov = {n: statistics.fmean(coverage[(n, g)] for g in groups) for n in sizes}
    md = [f"# 剖析：{label}（`{a.impl}`，`{params}`）\n",
          f"CPU {a.core}，单线程，只计用户态；每组一次 `perf stat`，bench 参数 `{a.bench_args}`；"
          f"锁定频率 {khz / 1e6:.3f} GHz。",
          "覆盖率 = 计时调用占整个进程的比例；其余是 1 次预热调用（同一内核）和分配、初始化，"
          "后者也被计数。",
          "FP 操作计数器按执行的通道计：只用了部分通道的向量指令（如 4 个通道只有 2 个有用）"
          "也按全部通道计，所以有效 FLOP 以计时为准，通道利用率 = 两者之比。\n",
          "| 组 | 指标 | 单位 | " + " | ".join(f"N={n}" for n in sizes) + " |",
          "| :--- | :--- | :--- | " + " | ".join("---:" for _ in sizes) + " |"]
    for g, key, label_, unit, vals in rows:
        md.append(f"| {g} | {label_} | {unit} | " +
                  " | ".join("—" if math.isnan(vals[n]) else f"{vals[n]:.3g}" for n in sizes) + " |")
    md.append("| — | 覆盖率 | % | " + " | ".join(f"{100 * cov[n]:.1f}" for n in sizes) + " |")
    text = "\n".join(md) + "\n"
    (out / "summary.md").write_text(text)
    print("\n" + text)
    low = [n for n in sizes if cov[n] < 0.9]
    if low:
        log(f"coverage below 90 % at N={','.join(low)}: setup is a visible part of the counts")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("impl")
    ap.add_argument("--label", default=None, help="name for the report (default: impl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core", default="2")
    ap.add_argument("--sizes", default="512,1023,1024,2048")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--bench", default="build/bench", help="path to bench executable")
    ap.add_argument("--bench-args",
                    default=f"--blocks 1 --warmup {WARMUP_CALLS} --batch 1 --reps 100000 --max-seconds 5")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild summary.md and metrics.csv from the counts already in --out")
    a = ap.parse_args()
    out = Path(a.out)
    sizes, groups = a.sizes.split(","), a.groups.split(",")
    if not a.report_only:
        measure(a, out, sizes, groups)
    report(a, out, sizes, groups)


if __name__ == "__main__":
    main()
