#!/usr/bin/env python3
"""Tier 1 curve summary (docs/EXPERIMENT_PLAN.md §5.1): per candidate and size, the median over
processes of each process's GFLOPS (from its median time), the ratio of each candidate to the
one before it in the given order, and the spread between processes (max/min - 1)."""
import argparse
import csv
import statistics
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("csv", nargs="+", help="bench summary CSVs (one row per candidate, size, process)")
    ap.add_argument("--order", required=True, help="labels in step order, comma-separated")
    ap.add_argument("-o", "--output", required=True)
    a = ap.parse_args()
    g = defaultdict(list)    # (label, N) -> GFLOPS per process
    t = defaultdict(list)    # (label, N) -> median seconds per process
    for path in a.csv:
        for r in csv.DictReader(open(path, newline="")):
            k = (r["label"], int(r["N"]))
            g[k].append(float(r["gflops"]))
            t[k].append(float(r["median_s"]))
    order = [x for x in a.order.split(",") if any(k[0] == x for k in g)]
    sizes = sorted({k[1] for k in g})
    med = {k: statistics.median(v) for k, v in g.items()}
    head = "| 候选 | " + " | ".join(f"N={n}" for n in sizes) + " |"
    rule = "| :--- | " + " | ".join("---:" for _ in sizes) + " |"

    def cell(k, fmt):
        return fmt(k) if k in med else "—"
    out = ["## GFLOPS（各进程中位耗时换算，跨进程取中位数）\n", head, rule]
    for x in order:
        out.append(f"| {x} | " + " | ".join(cell((x, n), lambda k: f"{med[k]:.2f}") for n in sizes) + " |")
    out += ["\n## 相对上一步的倍数\n", head, rule]
    for prev, x in zip(order, order[1:]):
        out.append(f"| {x} / {prev} | " + " | ".join(
            f"{med[(x, n)] / med[(prev, n)]:.2f}" if (x, n) in med and (prev, n) in med else "—"
            for n in sizes) + " |")
    out += ["\n## 进程间差异（max/min − 1）与进程数\n", head, rule]
    for x in order:
        out.append(f"| {x} | " + " | ".join(
            cell((x, n), lambda k: f"{100 * (max(g[k]) / min(g[k]) - 1):.1f}% ({len(g[k])})")
            for n in sizes) + " |")
    out += ["\n## 中位耗时（秒，跨进程取中位数）\n", head, rule]
    for x in order:
        out.append(f"| {x} | " + " | ".join(
            cell((x, n), lambda k: f"{statistics.median(t[k]):.4g}") for n in sizes) + " |")
    open(a.output, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
