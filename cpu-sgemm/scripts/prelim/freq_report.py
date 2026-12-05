"""Frequency stability report: busy-frequency trend, adjacent-batch frequency ratio, core spread,
temperatures.  usage: freq_report.py RESULT_DIR"""
import csv, os, statistics as st, sys
G = sys.argv[1]
pre = "freq" if os.path.exists(f"{G}/freq-1T-raw.csv") else "g3"  # g3-: runs before the renaming
cfgs = {"1T": [2], "8T-8p0": list(range(8)), "8T-0p8": list(range(8, 16)),
        "8T-4p4": [0, 1, 2, 3, 8, 9, 10, 11], "16T": list(range(16))}
for tag, cpus in cfgs.items():
    rows = [r for r in csv.DictReader(open(f"{G}/{pre}-{tag}-raw.csv")) if r["pmu_valid"] == "1"]
    t0 = int(rows[0]["start_mono_ns"])
    t = [(int(r["start_mono_ns"]) - t0) / 1e9 for r in rows]
    f = [int(r["user_cycles"]) / int(r["user_ref_cycles"]) for r in rows]
    w = [int(r["wall_ns"]) for r in rows]
    dur = t[-1]
    first = [x for x, s in zip(f, t) if s < 10]; last = [x for x, s in zip(f, t) if s > dur - 10]
    wf = [x for x, s in zip(w, t) if s < 10]; wl = [x for x, s in zip(w, t) if s > dur - 10]
    n = len(t); mt, mf = st.fmean(t), st.fmean(f)
    slope = sum((a - mt) * (b - mf) for a, b in zip(t, f)) / sum((a - mt) ** 2 for a in t) * 60 / mf
    adj = sorted(abs(b / a - 1) for a, b in zip(f, f[1:]))
    s = list(csv.DictReader(open(f"{G}/{pre}-{tag}-sampler.csv")))
    s = [r for r in s if 3 < float(r["t_s"]) < dur] or s  # loaded seconds only (all if too short)
    core_mean = [st.fmean(int(r[f"cpu{c}"]) for c in cpus) / 1000 for r in s]
    spread = [(max(int(r[f"cpu{c}"]) for c in cpus) - min(int(r[f"cpu{c}"]) for c in cpus)) / 1000 for r in s]
    print(f"{tag:7s} {dur:5.1f}s {n:5d} batches | C/R median {st.median(f):.4f} "
          f"first10s {st.median(first):.4f} last10s {st.median(last):.4f} slope {slope:+.3%}/min | "
          f"wall last/first {st.median(wl) / st.median(wf) - 1:+.2%}")
    print(f"        adjacent |f2/f1-1| p50 {adj[len(adj)//2]:.4%} p95 {adj[int(.95*len(adj))]:.4%} "
          f"max {adj[-1]:.4%} >=0.25%: {sum(x >= .0025 for x in adj)}/{len(adj)} | "
          f"cur_freq mean {min(core_mean):.0f}-{max(core_mean):.0f} MHz, core spread median "
          f"{st.median(spread):.0f} max {max(spread):.0f} MHz | "
          f"Tctl max {max(float(r['tctl']) for r in s):.1f} C, Tccd1/2 max "
          f"{max(float(r['tccd1']) for r in s):.1f}/{max(float(r['tccd2']) for r in s):.1f} C")
