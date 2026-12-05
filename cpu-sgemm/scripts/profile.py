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
import math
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
    ("G1", "flop_cyc", "FLOP/周期", "", lambda c: c["fp_ret_sse_avx_ops.all"] / c["cycles"]),
    ("G1", "peak", "占峰值（32 FLOP/周期）", "%",
     lambda c: 100 * c["fp_ret_sse_avx_ops.all"] / c["cycles"] / PEAK),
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("impl")
    ap.add_argument("--label", default=None, help="name for the report (default: impl)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--core", default="2")
    ap.add_argument("--sizes", default="512,1023,1024,2048")
    ap.add_argument("--groups", default=",".join(GROUPS))
    ap.add_argument("--bench-args",
                    default="--blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 5")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "perf").mkdir(parents=True, exist_ok=True)
    sizes, groups = a.sizes.split(","), a.groups.split(",")
    counts, coverage, params, bad = {}, {}, None, []
    for n in sizes:
        for g in groups:
            tag = f"N{n}-{g}"
            p = out / "perf" / tag
            cmd = ["perf", "stat", "-x,", "-o", f"{p}.txt", "-e", "{" + ",".join(GROUPS[g]) + "}:u",
                   "--", "taskset", "-c", a.core, "build/bench", "--impl", a.impl, "--sizes", n,
                   "--threads", "1", "--pmu", "off", *a.bench_args.split(),
                   "--raw", f"{p}-raw.csv", "--csv", f"{p}.csv"]
            t0 = time.monotonic()
            with open(out / "bench.log", "a") as f:
                f.write(f"\n### {tag}\n")
                f.flush()
                rc = subprocess.run(cmd, stdout=f, stderr=f).returncode
            elapsed = time.monotonic() - t0
            if rc != 0:
                sys.exit(f"{tag}: perf/bench exit {rc} (see {out}/bench.log)")
            c = parse_perf(f"{p}.txt")
            for ev in GROUPS[g]:
                if ev not in c or c[ev][1] < 100.0:
                    bad.append(f"{tag} {ev}: {c.get(ev, ('missing', 0))}")
            counts[(n, g)] = {ev: v for ev, (v, _) in c.items()}
            coverage[(n, g)] = timed_seconds(f"{p}-raw.csv") / elapsed
            row = next(csv.DictReader(open(f"{p}.csv", newline="")))
            params = row["params"]
            log(f"{tag}: {float(row['gflops']):.2f} GFLOPS, coverage {coverage[(n, g)]:.1%}")
    if bad:
        sys.exit("counters not scheduled for the whole run (multiplexed or not counted):\n  " +
                 "\n  ".join(bad))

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
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "metric", "label", "unit"] + [f"N{n}" for n in sizes])
        for g, key, label, unit, vals in rows:
            w.writerow([g, key, label, unit] + [f"{vals[n]:.6g}" for n in sizes])
    label = a.label or a.impl
    cov = {n: statistics.fmean(coverage[(n, g)] for g in groups) for n in sizes}
    md = [f"# 剖析：{label}（`{a.impl}`，`{params}`）\n",
          f"CPU {a.core}，单线程，只计用户态；每组一次 `perf stat`，bench 参数 `{a.bench_args}`。",
          "覆盖率 = 计时调用占整个进程的比例；其余是 1 次预热调用（同一内核）和分配、初始化，"
          "后者也被计数。\n",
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


if __name__ == "__main__":
    main()
