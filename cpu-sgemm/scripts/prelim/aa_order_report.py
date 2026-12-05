#!/usr/bin/env python3
"""A/A list-order test: does the A/A offset follow the list position or the label?

usage: aa_order_report.py FWD_CI.csv SWAP_CI.csv
Both CSVs come from tier2_ci.py --base A1 --new A2 (gain > 0: A2 faster). In FWD processes the
list is A1,A2 (A2 second); in SWAP processes it is A2,A1 (A1 second). With a slowdown p of the
second-listed candidate and a label effect L (0 for A/A):
    gain_fwd = L - p,  gain_swap = L + p  ->  p = (swap - fwd) / 2,  L = (fwd + swap) / 2
computed on per-process log effects, Welch interval.
"""
import csv, math, os, re, statistics as st, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tier2_ci import t_ppf  # noqa: E402


def per_process(path):
    out = {}
    for r in csv.DictReader(open(path)):
        g = [float(x) / 100 for x in re.findall(r":([-+0-9.]+)%", r["per_process_gain"])]
        out[(r["N"], r["threads"])] = [math.log1p(x) for x in g]
    return out


def half_combo(a, b, sign):
    """(mean(b) + sign*mean(a)) / 2 with a Welch 95 % interval."""
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    m = (st.fmean(b) + sign * st.fmean(a)) / 2
    se = math.sqrt(va + vb) / 2
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    t = t_ppf(0.975, df)
    return m, m - t * se, m + t * se


def pct(x):
    return f"{math.expm1(x):+.3%}"


fwd, swap = per_process(sys.argv[1]), per_process(sys.argv[2])
for key in sorted(fwd, key=lambda k: (int(k[1]), int(k[0]))):
    a, b = fwd[key], swap.get(key)
    if not b or len(a) < 2 or len(b) < 2:
        print(f"{key[1]}T N={key[0]}: not enough processes")
        continue
    p = half_combo(a, b, -1)
    lab = half_combo(a, b, +1)
    print(f"{key[1]}T N={key[0]}: gain(A2 vs A1) fwd {pct(st.fmean(a))} (R={len(a)}), "
          f"swap {pct(st.fmean(b))} (R={len(b)})")
    print(f"    second-listed slowdown p {pct(p[0])} [{pct(p[1])}, {pct(p[2])}]; "
          f"label effect L {pct(lab[0])} [{pct(lab[1])}, {pct(lab[2])}]")
    pos, lbl = p[1] > 0 or p[2] < 0, lab[1] > 0 or lab[2] < 0
    print("    -> " + ("follows the list position" if pos and not lbl else
                       "follows the label" if lbl and not pos else
                       "both terms nonzero" if pos and lbl else "no offset resolved"))
