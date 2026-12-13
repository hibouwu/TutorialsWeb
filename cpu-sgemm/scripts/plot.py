#!/usr/bin/env python3
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter


def main():
    parser = argparse.ArgumentParser(description="Plot SGEMM throughput by matrix size")
    parser.add_argument("csv")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    series = {}
    with open(args.csv, newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = (
                row.get("label") or row["impl"],  # label: impl unless renamed (name:label)
                int(row.get("threads") or 1),
                row.get("affinity") or "unknown",
                row.get("params") or "-",
            )
            series.setdefault(key, {}).setdefault(int(row["N"]), []).append(
                float(row["gflops"])
            )
    if not series:
        parser.error("CSV has no benchmark rows")

    plt.style.use("default")
    many = len(series) > 10
    fig_w = 9.2 if many else 6.4
    fig_h = max(5.6, 3.2 + 0.22 * len(series)) if many else 4.8
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), layout="constrained")
    ticks = set()
    for (name, threads, affinity, params), points in series.items():
        sizes = sorted(points)
        rates = [sum(points[n]) / len(points[n]) for n in sizes]
        label = (
            f"{name} ({threads}T, CPUs {affinity}, {params})"
            if params != "-"
            else f"{name} ({threads}T, CPUs {affinity})"
        )
        ax.plot(sizes, rates, marker="o", label=label)
        ticks.update(sizes)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(sorted(ticks)))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set(xlabel="Matrix size N", ylabel="GFLOPS")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7 if many else None)
    fig.savefig(args.output, transparent=True)


if __name__ == "__main__":
    main()
