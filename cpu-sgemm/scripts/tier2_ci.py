#!/usr/bin/env python3
"""Tier 2 paired analysis of bench raw.csv files (docs/METHODOLOGY.md §5.1, §5.3).

Unit of inference: the independent process (bench run, `run_id`). Blocks inside one
process share its memory layout, page colouring and code placement, so they are not
independent replicates of "start the experiment again".

  slot median      T_slot = median of wall_ns / K over the slot's batches
  block            T_c,b  = geometric mean of candidate c's slot medians in block b
                   delta_b = ln T_base,b - ln T_new,b      (> 0: `new` is faster)
  process          delta_r = mean of delta_b over the complete blocks of run r
  inference        t interval over the R process means (df = R - 1)
                   speedup S = exp(mean delta_r), gain g = S - 1, interval
                   [exp(L) - 1, exp(U) - 1], verdict per §5.3

A block is complete only if it has the design's full structure (ABBA/BAAB: 4 slots
x-y-y-x; Williams: 18 slots forming all six orders of the three labels), every slot
holds exactly the planned rep_idx 0..reps-1 (reps from the run's meta), and every row
of the block has the same K. Runs are grouped by configuration (N, threads, K and impl
per label, PMU stream, wait policy, placement, frequency policy and EPP, AC power,
design, warmup, reps); different configurations are reported separately, never merged.

--comparisons M (Bonferroni) widens every interval to level 1 - (1 - confidence) / M,
so that M pre-declared comparisons hold jointly at the stated confidence (§5.3).

--plan-only is the blind sample-size step of §5.3: it prints only s_R and the process
count needed (no mean, interval, verdict or per-process gain) and ends with the line
`processes_needed_max=<n|none>` (the largest over all groups; none: beyond 4096).

Exit status: 0 every group produced an interval; 1 input error; 2 some group or
planned size has fewer than two processes with complete blocks.
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from itertools import permutations

NORMAL = statistics.NormalDist()


# ---- Student t (central and noncentral) without SciPy ---------------------------

def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta (Numerical Recipes)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)),
                   -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _betai(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = (math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
           + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1.0 - x) / b


def t_cdf(t, df):
    tail = 0.5 * _betai(df / 2.0, 0.5, df / (df + t * t))
    return 1.0 - tail if t >= 0 else tail


def t_ppf(p, df):
    """Quantile of Student's t for p in (0.5, 1), by bracketing and bisection."""
    hi = 1.0
    while t_cdf(hi, df) < p:
        hi *= 2.0
    lo = 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def nct_sf(c, df, ncp, steps=2000):
    """P(T' > c) for noncentral t: integrate P(Z > c*u - ncp) over u = sqrt(chi2_df/df)."""
    if df < 3:
        lo, hi = 1e-9, 12.0
    else:
        spread = 9.0 / math.sqrt(2.0 * df)
        lo, hi = max(1e-9, 1.0 - spread), 1.0 + spread * (3.0 if df < 8 else 1.5)
    log_norm = (df / 2.0) * math.log(df / 2.0) + math.log(2.0) - math.lgamma(df / 2.0)
    # The integrand steps from 1 to 0 over a width of about 1/c in u: keep >= 20 nodes
    # across it (matters for df = 1, 2 at small alpha, e.g. under --comparisons).
    steps = max(steps, 2 * math.ceil(10.0 * (hi - lo) * c))
    h = (hi - lo) / steps
    total = 0.0
    for i in range(steps + 1):
        u = lo + i * h
        dens = math.exp(log_norm + (df - 1.0) * math.log(u) - df * u * u / 2.0)
        w = 1.0 if i in (0, steps) else (4.0 if i % 2 else 2.0)
        total += w * dens * (1.0 - NORMAL.cdf(c * u - ncp))
    return total * h / 3.0


def power_two_sided(m, s, effect, alpha):
    """Power of a two-sided one-sample t test on m units to exclude 0 (log effect)."""
    df = m - 1
    c = t_ppf(1 - alpha / 2, df)
    ncp = effect / (s / math.sqrt(m))
    return nct_sf(c, df, ncp) + nct_sf(c, df, -ncp)


def power_lower_bound(m, s, effect, bound, alpha):
    """P(two-sided CI lower limit > bound) when the true log effect is `effect`."""
    df = m - 1
    return nct_sf(t_ppf(1 - alpha / 2, df), df, (effect - bound) / (s / math.sqrt(m)))


def smallest_m(power_fn, target, limit=4096):
    """Smallest m >= 2 with power_fn(m) >= target (power increases with m)."""
    if power_fn(limit) < target:
        return None
    lo, hi = 2, limit
    while lo < hi:
        mid = (lo + hi) // 2
        if power_fn(mid) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


# ---- verdict (METHODOLOGY §5.3) ---------------------------------------------------

def verdict(lo, hi, thr):
    """(code, explanation); intervals are closed, thresholds symmetric."""
    if lo > thr:
        return "superior", "whole interval above +threshold"
    if hi < -thr:
        return "inferior", "whole interval below -threshold"
    if lo >= -thr and hi <= thr:
        return "equivalent", "interval inside [-threshold, +threshold]"
    if lo > 0:
        return "positive_undetermined", "above 0 but reaches below +threshold"
    if hi < 0:
        return "negative_undetermined", "below 0 but reaches above -threshold"
    return "inconclusive", "interval contains 0 and reaches past a threshold"


# ---- input -----------------------------------------------------------------------

def _parse_dim(s):
    return int(s) if s.isdigit() else s


def _group_sort_key(key):
    n, threads, cfg = key
    n_key = (0, n, "") if isinstance(n, int) else (1, 0, str(n))
    return (n_key, threads, cfg)


def _plan_sort_key(key):
    n, threads = key
    n_key = (0, n, "") if isinstance(n, int) else (1, 0, str(n))
    return (n_key, threads)


def load_meta(paths):
    metas = {}
    for path in paths:
        with open(path) as f:
            m = json.load(f)
        if m["run_id"] in metas:
            sys.exit(f"{path}: run_id {m['run_id']} given twice")
        metas[m["run_id"]] = m
    return metas


def _param_group_sig(p, strict=False):
    s = str(p)
    if strict or not s.startswith("jit-"):
        return s
    toks = s.split()
    keep_prefixes = ("l3dom=", "mtsup<=", "ws=")
    keep_substrings = ("nt>=", "ncnt=", "sk=", "colkc=")
    fixed = [toks[0]] + [
        t for t in toks[1:]
        if t.startswith(keep_prefixes) or any(sub in t for sub in keep_substrings)
    ]
    return " ".join(fixed)


def run_config(meta, n, base, new, blocks, strict_params=False):
    """Fingerprint of everything that must match before processes are pooled."""
    if meta is None:  # --pilot: what the raw rows themselves show
        rows = [r for b in blocks.values() for sl in b.values() for r in sl]
        k = {lab: sorted({r["K"] for r in rows if r["label"] == lab}) for lab in (base, new)}
        pmu = "on" if any(r["user_cycles"] for r in rows) else "off"
        return f"pilot-without-meta K={k[base]}/{k[new]} pmu={pmu}"
    k = {(e["N"], e["label"]): e["K"] for e in meta["batch"]}
    impl = {c["label"]: c["impl"] for c in meta["candidates"]}
    params = {c["label"]: c.get("params", "-") for c in meta["candidates"]}
    for lab in (base, new):
        if "fallback-scalar" in str(params.get(lab, "")):
            sys.exit(f"run {meta['run_id']}: candidate {lab!r} degraded to scalar fallback ({params[lab]!r})")
    env = meta.get("env", {})
    freq = meta.get("cpufreq", {})
    policies = sorted({"/".join(str(c.get(key)) for key in
                                ("scaling_governor", "scaling_max_freq",
                                 "energy_performance_preference"))
                       for c in freq.get("cpus", [])})
    p_base = _param_group_sig(params.get(base, "-"), strict_params)
    p_new = _param_group_sig(params.get(new, "-"), strict_params)
    ob_extra = []
    if impl.get(base) == "openblas" or impl.get(new) == "openblas":
        ob_raw = str(meta.get("openblas_config", ""))
        ob_tok = "Zen" if "Zen" in ob_raw else ("Cooperlake" if "Cooperlake" in ob_raw else ob_raw)
        ob_extra.append(f"ob_core={ob_tok}")
    return " ".join([
        f"design={meta['design']}", f"threads={meta['threads']}",
        f"K={k.get((n, base))}/{k.get((n, new))}",
        f"impl={impl.get(base)}/{impl.get(new)}",
        f"params={p_base!r}/{p_new!r}",
        f"pmu={'on' if meta['pmu']['active'] else 'off'}",
        f"wait={env.get('OMP_WAIT_POLICY')}/{env.get('GOMP_SPINCOUNT')}",
        f"cpus={meta['placement_start']['allowed_union']}",
        f"boost={freq.get('boost')}", f"policy={policies}", f"ac={meta.get('ac_online')}",
        f"warmup={meta['warmup']}", f"reps={meta['reps']}",
        f"max_seconds={meta['max_seconds']}", f"cache={meta['cache_mode']}",
    ] + ob_extra + ([f"epilogue={meta['epilogue']}"] if "epilogue" in meta else []))


def check_block(design, slots, labels, reps, expected_k=None):
    """Return None if the block is complete, else the reason."""
    want = {"abba": 4, "williams": 18}[design]
    if sorted(slots) != list(range(want)):
        return f"slots {sorted(slots)} != 0..{want - 1}"
    seq = []
    ks = set()
    for idx in range(want):
        rows = slots[idx]
        lab = {r["label"] for r in rows}
        if len(lab) != 1:
            return f"slot {idx} mixes labels {sorted(lab)}"
        slot_lab = lab.pop()
        seq.append(slot_lab)
        reps_seen = sorted(int(r["rep_idx"]) for r in rows)
        if reps_seen != list(range(reps)):
            return f"slot {idx} has {len(reps_seen)} rows, rep_idx not exactly 0..{reps - 1}"
        slot_ks = {int(r["K"]) for r in rows}
        ks |= slot_ks
        if expected_k is not None and slot_lab in expected_k:
            if slot_ks != {int(expected_k[slot_lab])}:
                return f"slot {idx} ({slot_lab}) K={sorted(slot_ks)} != frozen meta K={expected_k[slot_lab]}"
    if len(ks) != 1:
        return f"K varies inside the block {sorted(ks)}"
    if design == "abba":
        x, y = seq[0], seq[1]
        if x == y or seq != [x, y, y, x] or {x, y} != set(labels):
            return f"order {seq} is not ABBA/BAAB of {sorted(labels)}"
    else:
        if len(labels) != 3:
            return f"williams run has labels {sorted(labels)}"
        orders = [tuple(seq[i:i + 3]) for i in range(0, 18, 3)]
        if sorted(orders) != sorted(permutations(sorted(labels))):
            return "the six triples are not the six orders of the three labels"
    return None


# ---- main --------------------------------------------------------------------------

class Parser(argparse.ArgumentParser):
    def error(self, message):  # exit 1 for input errors; 2 means "no interval"
        self.print_usage(sys.stderr)
        sys.exit(f"{self.prog}: error: {message}")


def main():
    ap = Parser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="+", help="raw.csv files written by bench --raw")
    ap.add_argument("--meta", nargs="*", default=[], help="meta.json of every run in the raw files")
    ap.add_argument("--base", required=True, help="label of the reference candidate")
    ap.add_argument("--new", required=True, help="label of the candidate under test")
    ap.add_argument("--threshold", type=float, default=0.01,
                    help="smallest practically relevant gain, e.g. 0.01 = 1%% (A/A: 0.005)")
    ap.add_argument("--confidence", type=float, default=0.95, choices=[0.95, 0.99])
    ap.add_argument("--comparisons", type=int, default=1,
                    help="Bonferroni: number of comparisons that must hold jointly (default 1)")
    ap.add_argument("--power", type=float, default=0.80,
                    help="power for the process-count plan, in (0.5, 0.999]")
    ap.add_argument("--plan-gain", type=float,
                    help="assumed true gain (> threshold) for planning a 'superior' verdict")
    ap.add_argument("--freq-tol", type=float, default=0.0025, help="paired |f ratio - 1| limit")
    ap.add_argument("--pilot", action="store_true",
                    help="allow runs without meta (planned reps = largest slot); not for formal results")
    ap.add_argument("--csv", help="write one result row per configuration group to this file")
    ap.add_argument("--plan-only", action="store_true",
                    help="blind planning: print s_R and processes needed, not the effect (§5.3)")
    ap.add_argument("--strict-params", action="store_true",
                    help="split groups if adaptive runtime JIT chooses different tile geometries across processes")
    a = ap.parse_args()
    if a.base == a.new:
        ap.error("--base and --new must be different labels (A/A uses two labels of one impl)")
    if not 0 < a.threshold < 1 or not 0.5 < a.power <= 0.999 or not 0 < a.freq_tol < 1:
        ap.error("--threshold and --freq-tol must be in (0, 1), --power in (0.5, 0.999]")
    if not 1 <= a.comparisons <= 20:
        ap.error("--comparisons must be in 1..20")
    if a.plan_gain is not None and a.plan_gain <= a.threshold:
        ap.error("--plan-gain must exceed --threshold")
    if a.plan_only and a.csv:
        ap.error("--plan-only prints no result rows; drop --csv")
    if a.csv and os.path.exists(a.csv):
        for p in a.raw + a.meta:
            if os.path.samefile(a.csv, p):
                ap.error(f"--csv {a.csv} is one of the inputs")

    metas = load_meta(a.meta)
    # run_id -> N -> block_id -> slot_idx -> rows
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    run_labels = defaultdict(set)
    run_design = defaultdict(set)
    run_threads = {}
    for path in a.raw:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                rid = r["run_id"]
                runs[rid][_parse_dim(r["N"])][int(r["block_id"])][int(r["slot_idx"])].append(r)
                run_labels[rid].add(r["label"])
                run_design[rid].add(r["design"])
                run_threads[rid] = int(r["threads"])

    missing = sorted(set(runs) - set(metas))
    if missing and not a.pilot:
        sys.exit(f"no --meta for {len(missing)} run(s), e.g. {missing[0]}; "
                 "formal analysis needs every run's meta (or pass --pilot)")
    for rid, ds in run_design.items():
        if len(ds) != 1 or not ds <= {"abba", "williams"}:
            sys.exit(f"run {rid} has design {sorted(ds)}: Tier 2 needs abba or williams")
    used = [rid for rid in runs if {a.base, a.new} <= run_labels[rid]]
    if not used:
        sys.exit(f"no run contains both labels {a.base!r} and {a.new!r}")

    groups = defaultdict(lambda: {"runs": {}, "dropped": [], "fr": [], "blocks": 0, "params_seen": defaultdict(int)})
    planned = set()
    for rid in used:
        meta = metas.get(rid)
        design = next(iter(run_design[rid]))
        labels = run_labels[rid]
        sizes = {e["N"] for e in meta["batch"]} if meta else set(runs[rid])
        for n in sizes:
            planned.add((n, run_threads[rid]))
        for n, blocks in runs[rid].items():
            g = groups[(n, run_threads[rid], run_config(meta, n, a.base, a.new, blocks, a.strict_params))]
            if meta is not None:
                pmap = {c["label"]: c.get("params", "-") for c in meta["candidates"]}
                g["params_seen"][f"{pmap.get(a.base, '-')} -> {pmap.get(a.new, '-')}"] += 1
            reps = int(meta["reps"]) if meta else max(len(s) for b in blocks.values() for s in b.values())
            exp_k = ({e["label"]: e["K"] for e in meta["batch"] if e["N"] == n}
                     if meta else None)
            deltas = []
            for bid in sorted(blocks):
                slots = blocks[bid]
                why = check_block(design, slots, labels, reps, exp_k)
                if why:
                    g["dropped"].append(f"{rid}:N{n}:b{bid}:{why}")
                    continue
                logs = {a.base: [], a.new: []}
                freq = {a.base: [], a.new: []}
                for rows in slots.values():
                    lab = rows[0]["label"]
                    if lab not in logs:
                        continue
                    k = int(rows[0]["K"])
                    logs[lab].append(math.log(statistics.median(int(r["wall_ns"]) / k for r in rows)))
                    freq[lab] += [int(r["user_cycles"]) / int(r["user_ref_cycles"])
                                  for r in rows if r["pmu_valid"] == "1" and r["user_ref_cycles"]]
                deltas.append(statistics.fmean(logs[a.base]) - statistics.fmean(logs[a.new]))
                half = reps * len(logs[a.base]) / 2
                if len(freq[a.base]) >= half and len(freq[a.new]) >= half:
                    g["fr"].append(statistics.median(freq[a.new]) / statistics.median(freq[a.base]) - 1)
            g["blocks"] += len(deltas)
            if deltas:
                g["runs"][rid] = deltas
            else:
                g["dropped"].append(f"{rid}:N{n}:no complete block")

    alpha = (1 - a.confidence) / a.comparisons  # per-interval level (Bonferroni)
    level = f"{a.confidence:.0%}" if a.comparisons == 1 else f"{1 - alpha:.3%}"
    status = 0
    rows_out = []
    with_interval = set()
    plan_needs = []
    if a.plan_only:
        print("plan-only: effect, interval and verdict are not shown (§5.3 blind planning)")
    print(f"base={a.base}  new={a.new}  threshold={a.threshold:.3%}  confidence={a.confidence:.0%}  "
          f"unit=process  (gain g > 0: new is faster)")
    if a.comparisons > 1:
        print(f"Bonferroni: {a.comparisons} comparisons, each interval at {1 - alpha:.4%}")
    for (n, threads, cfg) in sorted(groups, key=_group_sort_key):
        g = groups[(n, threads, cfg)]
        run_means = {rid: statistics.fmean(d) for rid, d in g["runs"].items()}
        r = len(run_means)
        print(f"\nN={n} threads={threads} processes={r} blocks={g['blocks']} dropped={len(g['dropped'])}")
        print(f"  config: {cfg}")
        if g["params_seen"]:
            p_desc = "; ".join(f"{k} ({cnt}p)" for k, cnt in sorted(g["params_seen"].items()))
            print(f"  observed params: {p_desc}")
        for item in g["dropped"]:
            print(f"  dropped {item}")
        per_run = "; ".join(f"{rid}:{math.expm1(v):+.4%}({len(g['runs'][rid])}b)"
                            for rid, v in sorted(run_means.items()))
        if per_run and not a.plan_only:
            print("  per-process gain: " + "; ".join(
                f"{rid[-6:]}:{math.expm1(v):+.3%}({len(g['runs'][rid])}b)"
                for rid, v in sorted(run_means.items())))
        row = {"base": a.base, "new": a.new, "N": n, "threads": threads, "config": cfg,
               "processes": r, "blocks": g["blocks"], "dropped": len(g["dropped"]),
               "per_process_gain": per_run, "dropped_detail": " | ".join(g["dropped"]),
               "confidence": a.confidence, "comparisons": a.comparisons,
               "threshold": a.threshold}
        if r < 2:
            print("  fewer than 2 processes with complete blocks: no interval")
            row["verdict"] = "no_interval"
            rows_out.append(row)
            status = 2
            continue
        with_interval.add((n, threads))
        v = list(run_means.values())
        mean, s = statistics.fmean(v), statistics.stdev(v)
        tq = t_ppf(1 - alpha / 2, r - 1)
        lo_d, hi_d = mean - tq * s / math.sqrt(r), mean + tq * s / math.sqrt(r)
        gain, lo, hi = math.expm1(mean), math.expm1(lo_d), math.expm1(hi_d)
        code, why = verdict(lo, hi, a.threshold)
        if a.plan_only:
            print(f"  s_process={s:.4f} df={r - 1}")
        else:
            print(f"  speedup S={math.exp(mean):.5f} [{math.exp(lo_d):.5f}, {math.exp(hi_d):.5f}]  "
                  f"gain g={gain:+.3%}  {level} CI [{lo:+.3%}, {hi:+.3%}]  "
                  f"s_process={s:.4f} df={r - 1}")
            print(f"  verdict: {code} ({why})")
        # Descriptive only: within-process block spread, not part of the inference.
        dfw = g["blocks"] - r
        if dfw > 0:
            ss = sum((x - run_means[rid]) ** 2 for rid, d in g["runs"].items() for x in d)
            sw = math.sqrt(ss / dfw)
            print(f"  within-process block sd={sw:.4f}; between-process sd={s:.4f} "
                  f"(expected from block noise alone {sw / math.sqrt(g['blocks'] / r):.4f})")
        eff = math.log1p(a.threshold)
        need = (smallest_m(lambda m: power_two_sided(m, s, eff, alpha), a.power) if s > 0 else 2)
        print(f"  processes needed to exclude 0 with {a.power:.0%} power if true g = "
              f"{a.threshold:.2%}: {need}")
        need_sup = ""
        if a.plan_gain is not None:
            need_sup = (smallest_m(lambda m: power_lower_bound(m, s, math.log1p(a.plan_gain), eff, alpha),
                                   a.power) if s > 0 else 2)
            print(f"  processes needed for 'superior' with {a.power:.0%} power if true g = "
                  f"{a.plan_gain:.2%}: {need_sup}")
        plan_needs.append(need_sup if a.plan_gain is not None else need)
        fr = g["fr"]
        over = sum(abs(x) >= a.freq_tol for x in fr)
        if fr:
            print(f"  freq ratio f_new/f_base-1: checked {len(fr)}/{g['blocks']} blocks, "
                  f"median {statistics.median(fr):+.3%}, |.|>={a.freq_tol:.2%} in {over}")
        else:
            print(f"  freq ratio: 0/{g['blocks']} blocks checkable (PMU off or too few valid batches)")
        if over:
            sys.stdout.flush()  # keep the warning next to its group in a merged log
            print(f"warning: N={n} threads={threads}: {over} block(s) with paired frequency "
                  f"|f_new/f_base - 1| >= {a.freq_tol:.2%} (METHODOLOGY §3.3); "
                  "the verdict assumes equal frequency", file=sys.stderr)
        row.update(speedup=f"{math.exp(mean):.6f}", gain=f"{gain:.6f}", gain_lo=f"{lo:.6f}",
                   gain_hi=f"{hi:.6f}", s_process=f"{s:.6f}", verdict=code,
                   processes_needed_detect=need, processes_needed_superior=need_sup,
                   freq_blocks_checked=len(fr), freq_blocks_over=over,
                   freq_ratio_median=f"{statistics.median(fr):.6f}" if fr else "")
        rows_out.append(row)

    for n, threads in sorted(planned - with_interval, key=_plan_sort_key):
        print(f"N={n} threads={threads}: no configuration group reached 2 processes "
              "with complete blocks", file=sys.stderr)
        status = 2

    if a.plan_only:
        worst = "none" if None in plan_needs else max(plan_needs, default=0)
        print(f"processes_needed_max={worst}")
    if a.csv:
        fields = ["base", "new", "N", "threads", "config", "processes", "blocks", "dropped",
                  "speedup", "gain", "gain_lo", "gain_hi", "s_process", "confidence", "comparisons",
                  "threshold",
                  "verdict", "processes_needed_detect", "processes_needed_superior",
                  "freq_blocks_checked", "freq_blocks_over", "freq_ratio_median",
                  "per_process_gain", "dropped_detail"]
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            w.writeheader()
            w.writerows(rows_out)
    sys.exit(status)


if __name__ == "__main__":
    main()
