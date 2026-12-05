"""PMU wall-clock offset: processes alternate --pmu on/off; per-process median of wall_ns/K,
offset = mean ln(on) - mean ln(off), t interval over pairs (link check, METHODOLOGY §4.4 and §6.1)."""
import csv, math, os, statistics, sys
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); from tier2_ci import t_ppf
for path in sys.argv[1:]:
    per = defaultdict(list); mode = {}
    for r in csv.DictReader(open(path)):
        per[r["run_id"]].append(int(r["wall_ns"]) / int(r["K"]))
        mode[r["run_id"]] = "on" if r["user_cycles"] else "off"
    runs = sorted(per)                     # run_id starts with a timestamp: launch order
    med = [(mode[x], statistics.median(per[x])) for x in runs]
    on = [math.log(v) for m, v in med if m == "on"]; off = [math.log(v) for m, v in med if m == "off"]
    d = [a - b for a, b in zip(on, off)]   # pairs in launch order (on/off/off/on ...)
    m, s = statistics.fmean(d), statistics.stdev(d); h = t_ppf(0.975, len(d) - 1) * s / math.sqrt(len(d))
    print(f"{path.split('/')[-1]:28s} pairs={len(d)} offset(on/off-1)={math.expm1(m):+.4%} "
          f"95% CI [{math.expm1(m-h):+.4%}, {math.expm1(m+h):+.4%}]  sd_pair={s:.4%}")
