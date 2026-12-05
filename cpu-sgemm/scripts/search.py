#!/usr/bin/env python3
"""Per-technique parameter search (docs/EXPERIMENT_PLAN.md §3); run through experiments/search.sh.

Stages (a stage is skipped when the version has nothing for it):
  A  shape screening: every candidate shape with 2-3 blockings that meet the EVOLUTION §2.3
     constraints, plus the source default (and the locked values, if any)
  B  blocking refinement: one grid step up and down in mc, nc and kc around the best candidate
     of each kept shape (v2/v3: the BS grid)
  C  prefetch distances and switches, one at a time from the best candidate so far
  D  the top 3 so far re-measured together over D_ROUNDS rounds; the highest median wins
Every candidate is its own build with all of this version's macros given as -D flags, checked
with verify before it is timed. A round runs every candidate of the stage once, in a shuffled
order, each in a new process over all search sizes (forward order in odd rounds, reverse in
even ones). A process's objective is the geometric mean GFLOPS over the sizes; a candidate's
score is the median over the rounds.
"""
import argparse
import csv
import math
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

L1, L2 = 32 * 1024, 1024 * 1024
KC_GRID = [64, 96, 128, 160, 192, 256, 320, 384, 512, 768]
NC_GRID = [256, 512, 1024, 2048]
BS_GRID = [16, 32, 48, 64, 96, 128, 192, 256]
AVX2_SHAPES = [(8, 8), (12, 8), (4, 16), (6, 16)]                         # EVOLUTION v7
AVX512_SHAPES = [(8, 16), (14, 16), (16, 16), (24, 16), (8, 32), (12, 32)]  # EVOLUTION v8
SWITCH_VALUES = {"pfa": range(5), "pfb": range(5), "pka": range(3), "pkb": range(3),
                 "pfc": range(2), "fence": range(2)}
PF = ("pfa", "pfb", "pka", "pkb", "pfc")
MACRO = {"bs": "BS", "mr": "MR", "nr": "NR", "mc": "MC", "nc": "NC", "kc": "KC",
         "pfa": "PREFETCH_A_LINES", "pfb": "PREFETCH_B_LINES", "pka": "PACK_A_LINES",
         "pkb": "PACK_B_ROWS", "pfc": "PREFETCH_C", "fence": "SCHEDULE_FENCE"}
SHORT = {m: s for s, m in MACRO.items()}

# version: implementation, source file, vector lanes (0: BS kernel), shapes, searched switches.
# v7's fence stays on (it is the change step 07 compares); v9's assembly handles 12x32 only.
VERSIONS = {
    "v2": ("blocked", "v2_blocked.c", 0, None, ()),
    "v3": ("avx2_8x8", "v3_avx2_8x8.c", 0, None, ()),
    "v4": ("avx2_gotoblas_pack", "v4_avx2_gotoblas_pack.c", 8, AVX2_SHAPES, ()),
    "v5": ("avx2_unroll", "v5_avx2_unroll.c", 8, AVX2_SHAPES, ()),
    "v6": ("avx2_prefetch", "v6_avx2_prefetch.c", 8, AVX2_SHAPES, PF),
    "v7": ("avx2_params_tuned", "v7_avx2_params_tuned.c", 8, AVX2_SHAPES, PF),
    "v8": ("avx512_params_tuned", "v8_avx512_params_tuned.c", 16, AVX512_SHAPES, PF + ("fence",)),
    "v9": ("avx512_asm", "v9_avx512_asm.c", 16, [(12, 32)], PF),
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def source_defaults(v, src):
    """The #ifndef-guarded defaults of version v in its source file."""
    text = Path("src", src).read_text()
    found = re.findall(rf"#ifndef SGEMM_{v.upper()}_(\w+)\n#define SGEMM_{v.upper()}_\1 (\d+)", text)
    return {SHORT[m]: int(x) for m, x in found if m in SHORT}


def locked_values(v):
    text = Path("src/sgemm_tuned.h").read_text()
    m = re.search(rf"/\* BEGIN {v}:.*?/\* END {v} \*/", text, re.S)
    if not m:
        return None
    return {SHORT[k]: int(x) for k, x in re.findall(rf"#define SGEMM_{v.upper()}_(\w+) (\d+)", m[0])}


def params_str(v, c):
    """The string the kernel exports for the `params` column (src/runtime.h)."""
    k = int(v[1:])
    if "bs" in c:
        return f"BS={c['bs']}"
    s = f"{c['mr']}x{c['nr']}/{c['mc']}x{c['nc']}x{c['kc']}"
    if k >= 6:
        s += "".join(f" {p}={c[p]}" for p in PF)
    if k >= 7:
        s += f" fence={c['fence']}"
    return s


def round_to(x, m):
    return max(m, int(x) // m * m)


def valid(c, lanes):
    if "bs" in c:
        return 0 < c["bs"] <= 46340
    return (0 < c["mr"] <= 32 and c["nr"] in (lanes, 2 * lanes) and c["mr"] <= c["mc"]
            and all(0 < c[p] <= 46340 for p in ("mc", "nc", "kc")) and c["nc"] % c["nr"] == 0)


def stage_a_blockings(mr, nr):
    """4 (mc, nc, kc) per shape, a 2x2 design. kc at both ends of the L1d band: B micro-panel
    kc*nr*4 B at 0.375-0.75 of L1d (EVOLUTION §2.3 lets nr=32 go down to kc=96), kc <= 512.
    mc so that the A block mc*kc*4 B fills 0.1 or 0.4 of L2: the defaults from earlier tuning
    sit near 0.1, below EVOLUTION's 0.25-0.6, so both ends are tried. nc=512."""
    kcs = [kc for kc in KC_GRID if 0.375 * L1 <= kc * nr * 4 <= 0.75 * L1 and kc <= 512]
    return [(round_to(alpha * L2 / 4 / kc, mr), 512, kc)
            for kc in sorted({kcs[0], kcs[-1]}) for alpha in (0.1, 0.4)]


def neighbours(c):
    """One grid step up and down in mc, nc and kc (mc in steps of about 25 %, kept a multiple of mr)."""
    out = []
    step = max(c["mr"], round(0.25 * c["mc"] / c["mr"]) * c["mr"])
    for mc in (c["mc"] - step, c["mc"] + step):
        out.append(dict(c, mc=mc))
    for grid, p in ((NC_GRID, "nc"), (KC_GRID, "kc")):
        g = sorted(set(grid) | {c[p]})
        i = g.index(c[p])
        for j in (i - 1, i + 1):
            if 0 <= j < len(g):
                out.append(dict(c, **{p: g[j]}))
    return out


class Search:
    def __init__(self, a):
        self.a = a
        self.v = a.version
        self.impl, self.src, self.lanes, self.shapes, self.switches = VERSIONS[self.v]
        self.out = Path(a.out)
        self.work = Path(a.work)
        self.sizes = a.sizes.split(",")
        self.rng = random.Random(a.seed)
        self.default = source_defaults(self.v, self.src)
        self.locked = locked_values(self.v)
        self.cands = {}      # params string -> candidate dict
        self.binary = {}     # params string -> build directory, or None if it failed
        self.scores = {}     # params string -> {stage: [objective per round]}
        self.stage_of = {}   # params string -> first stage it was measured in
        (self.out / "runs").mkdir(parents=True, exist_ok=True)
        self.cand_csv = csv.writer(open(self.out / "candidates.csv", "w", newline=""))
        self.cand_csv.writerow(["params", "stage", "flags", "build", "verify"])
        self.obj_csv = csv.writer(open(self.out / "objectives.csv", "w", newline=""))
        self.obj_csv.writerow(["stage", "round", "position", "params", "objective_gflops",
                               "min_freq_ratio"] + [f"gflops_{n}" for n in self.sizes])
        self.notes = []

    # ---- building -----------------------------------------------------------------------
    def flags(self, c):
        return " ".join(f"-DSGEMM_{self.v.upper()}_{MACRO[p]}={c[p]}" for p in sorted(c))

    def build(self, key, stage):
        c = self.cands[key]
        b = self.work / "build"
        flags = self.flags(c)
        log(f"build  {key}")
        with open(self.out / "build.log", "a") as f:
            f.write(f"\n### {key}\n### {flags}\n")
            f.flush()
            ok = subprocess.run(["cmake", "-S", ".", "-B", str(b), "-DCMAKE_BUILD_TYPE=Release",
                                 f"-DCMAKE_C_FLAGS={flags}"], stdout=f, stderr=f).returncode == 0
            ok = ok and subprocess.run(["cmake", "--build", str(b), "-j", "--target", "bench",
                                        "verify"], stdout=f, stderr=f).returncode == 0
        verified = False
        if ok:
            d = self.work / f"c{len(self.binary):03d}"
            d.mkdir()
            for x in ("bench", "verify"):
                shutil.copy2(b / x, d / x)
            verified = self.verify(d, key)
            self.binary[key] = d if verified else None
        else:
            self.binary[key] = None
            self.notes.append(f"build failed: {key} (build.log)")
            log(f"BUILD FAILED {key}")
        self.cand_csv.writerow([key, stage, flags, int(ok), int(verified)])

    def verify(self, d, key):
        with open(self.out / "verify.log", "a") as f:
            f.write(f"\n### {key}\n")
            f.flush()
            ok = True
            for sizes in ([], ["--sizes", "1023,1025"]):  # default sizes include 63/64/65/257
                r = subprocess.run(["taskset", "-c", self.a.core, str(d / "verify"), "--impl",
                                    self.impl, "--threads", "1", *sizes], stdout=f, stderr=f)
                ok = ok and r.returncode == 0
        if not ok:
            self.notes.append(f"verify FAILED: {key} (verify.log)")
            log(f"VERIFY FAILED {key}")
        return ok

    # ---- timing -------------------------------------------------------------------------
    def run_process(self, key, stage, rnd, pos):
        sizes = self.sizes if rnd % 2 else self.sizes[::-1]
        tag = f"{stage}-r{rnd}-{pos:02d}"
        csv_path = self.out / "runs" / f"{tag}.csv"
        cmd = ["taskset", "-c", self.a.core, str(self.binary[key] / "bench"), "--impl", self.impl,
               "--sizes", ",".join(sizes), "--threads", "1", *self.a.bench_args.split(),
               "--session", f"search-{self.v}-{tag}", "--csv", str(csv_path),
               "--raw", str(self.out / "raw.csv")]
        with open(self.out / "bench.log", "a") as f:
            f.write(f"\n### {tag} {key}\n")
            f.flush()
            rc = subprocess.run(cmd, stdout=f, stderr=f).returncode
        if rc != 0:
            self.notes.append(f"bench exit {rc}: {tag} {key} (bench.log)")
            log(f"BENCH FAILED {tag} {key}")
            return None
        rows = list(csv.DictReader(open(csv_path, newline="")))
        if {r["params"] for r in rows} != {key}:
            sys.exit(f"{tag}: bench reports params {sorted({r['params'] for r in rows})}, "
                     f"expected {key!r}: the -D flags did not reach the kernel")
        g = {r["N"]: float(r["gflops"]) for r in rows}
        obj = math.exp(statistics.fmean(math.log(g[n]) for n in self.sizes))
        fr = [float(r["freq_ratio"]) for r in rows if r["freq_ratio"] not in ("", "nan")]
        min_fr = min(fr) if fr else float("nan")
        if fr and min_fr < 0.99:
            self.notes.append(f"frequency ratio {min_fr:.3f} < 0.99: {tag} {key}")
        self.obj_csv.writerow([stage, rnd, pos, key, f"{obj:.4f}", f"{min_fr:.4f}"] +
                              [f"{g[n]:.4f}" for n in self.sizes])
        return obj

    def measure(self, stage, keys, rounds):
        keys = [k for k in dict.fromkeys(keys)]
        for k in keys:
            if k not in self.binary:
                self.build(k, stage)
        keys = [k for k in keys if self.binary[k]]
        if not keys:
            sys.exit(f"stage {stage}: no candidate built and verified")
        log(f"stage {stage}: {len(keys)} candidates x {rounds} rounds")
        for k in keys:
            self.scores.setdefault(k, {})[stage] = []
            self.stage_of.setdefault(k, stage)
        for rnd in range(1, rounds + 1):
            order = keys[:]
            self.rng.shuffle(order)
            for pos, k in enumerate(order):
                obj = self.run_process(k, stage, rnd, pos)
                if obj is not None:
                    self.scores[k][stage].append(obj)
            log(f"stage {stage}: round {rnd}/{rounds} done")
        table = sorted(keys, key=lambda k: -self.score(k, stage))
        self.report(stage, table)
        return table

    def score(self, k, stage=None):
        """Median objective in `stage`, or the best stage median so far (A-C ranking)."""
        if stage:
            xs = self.scores[k].get(stage, [])
            return statistics.median(xs) if xs else float("-inf")
        return max(self.score(k, s) for s in self.scores[k])

    def report(self, stage, table):
        best = self.score(table[0], stage)
        lines = [f"\n## Stage {stage}\n", "| rank | params | median GFLOPS | vs best | rounds |",
                 "| ---: | :--- | ---: | ---: | :--- |"]
        for i, k in enumerate(table, 1):
            s = self.score(k, stage)
            xs = " ".join(f"{x:.2f}" for x in self.scores[k][stage])
            lines.append(f"| {i} | `{k}` | {s:.2f} | {100 * (s / best - 1):+.2f}% | {xs} |")
        text = "\n".join(lines) + "\n"
        print(text, flush=True)
        with open(self.out / "results.md", "a") as f:
            f.write(text)

    # ---- stages -------------------------------------------------------------------------
    def add(self, c):
        if not valid(c, self.lanes):
            return None
        k = params_str(self.v, c)
        self.cands.setdefault(k, c)
        return k

    def base_candidates(self):
        out = [self.add(dict(self.default))]
        if self.locked:
            out.append(self.add(dict(self.default, **self.locked)))
        return [k for k in out if k]

    def run(self):
        a = self.a
        cap = (lambda ks: ks[:3]) if a.quick else (lambda ks: ks)
        with open(self.out / "results.md", "w") as f:
            f.write(f"# Search {self.v} ({self.impl})\n\nsizes {a.sizes}; objective: geometric "
                    f"mean GFLOPS; score: median over rounds; seed {a.seed}; bench {a.bench_args}\n"
                    f"source default: `{params_str(self.v, self.default)}`; locked before: "
                    f"`{params_str(self.v, dict(self.default, **self.locked)) if self.locked else '-'}`\n")
        if self.lanes == 0:                                       # v2, v3: BS grid only
            keys = self.base_candidates() + [self.add(dict(self.default, bs=b)) for b in BS_GRID]
            self.measure("B", cap(keys), a.rounds)
        else:
            keys = self.base_candidates()
            for mr, nr in self.shapes:
                for mc, nc, kc in stage_a_blockings(mr, nr):
                    keys.append(self.add(dict(self.default, mr=mr, nr=nr, mc=mc, nc=nc, kc=kc)))
            table = self.measure("A", cap([k for k in keys if k]), a.rounds)
            # Keep the 2 best shapes, and a 3rd within 3 % of the best.
            shape_best = {}
            for k in table:
                shape_best.setdefault((self.cands[k]["mr"], self.cands[k]["nr"]), k)
            ranked = list(shape_best.values())
            kept = ranked[:2] + [k for k in ranked[2:3]
                                 if self.score(k, "A") >= 0.97 * self.score(ranked[0], "A")]
            keys = [n for k in kept for n in map(self.add, neighbours(self.cands[k])) if n]
            keys = [k for k in keys if k not in self.scores]
            if keys:
                self.measure("B", cap(keys), a.rounds)
            if self.switches:
                best = max(self.scores, key=self.score)
                c0 = self.cands[best]
                keys = [self.add(dict(c0, **{p: x})) for p in self.switches
                        for x in SWITCH_VALUES[p] if x != c0[p]]
                keys = [k for k in keys if k and k not in self.scores]
                if keys:
                    self.measure("C", cap(keys), a.rounds)
        top = sorted(self.scores, key=self.score, reverse=True)[:2 if a.quick else 3]
        table = self.measure("D", top, a.d_rounds)
        return table

    def section(self, table):
        win, s1 = table[0], self.score(table[0], "D")
        c = self.cands[win]
        lines = [f"/* BEGIN {self.v}: {self.impl}; experiments/search.sh {time.strftime('%Y-%m-%d')}, "
                 f"{self.out}", f" * `{win}`: {s1:.2f} GFLOPS (geometric mean over N={self.a.sizes}, "
                 f"median of {len(self.scores[win]['D'])} processes)"]
        if len(table) > 1:
            s2 = self.score(table[1], "D")
            lines.append(f" * runner-up `{table[1]}`: {s2:.2f} ({100 * (s2 / s1 - 1):+.2f}%)")
        lines[-1] += " */"
        for p in sorted(c):
            m = f"SGEMM_{self.v.upper()}_{MACRO[p]}"
            lines += [f"#ifndef {m}", f"#define {m} {c[p]}", "#endif"]
        lines.append(f"/* END {self.v} */")
        return "\n".join(lines) + "\n"


def write_section(v, section):
    """Replace version v's section in src/sgemm_tuned.h, or insert it in version order."""
    p = Path("src/sgemm_tuned.h")
    text = p.read_text()
    pat = re.compile(rf"/\* BEGIN {v}:.*?/\* END {v} \*/\n", re.S)
    if pat.search(text):
        text = pat.sub(lambda _: section, text)
    else:
        later = [m.start() for m in re.finditer(r"^/\* BEGIN v(\d+):", text, re.M)
                 if int(m[1]) > int(v[1:])]
        at = later[0] if later else text.rindex("#endif")
        text = text[:at] + section + "\n" + text[at:]
    p.write_text(text)


def check_locked(a, impl, expected):
    """Rebuild build/ and confirm it now reports the locked parameters and still verifies."""
    log("rebuilding build/ with the locked values")
    subprocess.run(["cmake", "--build", "build", "-j"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["taskset", "-c", a.core, "build/verify", "--impl", impl, "--threads", "1"],
                   check=True, stdout=subprocess.DEVNULL)
    tmp = Path(a.out) / "locked-check.csv"
    subprocess.run(["taskset", "-c", a.core, "build/bench", "--impl", impl, "--sizes", "64",
                    "--reps", "1", "--warmup", "0", "--pmu", "off", "--csv", str(tmp)],
                   check=True, stdout=subprocess.DEVNULL)
    got = {r["params"] for r in csv.DictReader(open(tmp, newline=""))}
    if got != {expected}:
        sys.exit(f"build/ reports {got}, expected {expected!r}")
    log(f"build/ now runs {impl} with `{expected}` (verify passed)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", choices=sorted(VERSIONS, key=lambda v: int(v[1:])))
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="scratch directory for candidate builds")
    ap.add_argument("--core", default="2")
    ap.add_argument("--sizes", default="128,256,512,1024,2048")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--d-rounds", type=int, default=8)
    ap.add_argument("--bench-args", default="--blocks 1 --warmup 2 --reps 10 --max-seconds 30")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: at most 3 candidates a stage")
    ap.add_argument("--lock", action="store_true", help="write the winner into src/sgemm_tuned.h")
    a = ap.parse_args()
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(2**31)
    s = Search(a)
    t0 = time.time()
    table = s.run()
    section = s.section(table)
    (Path(a.out) / "tuned-section.h").write_text(section)
    with open(Path(a.out) / "results.md", "a") as f:
        f.write(f"\n## Winner\n\n```c\n{section}```\n")
        if s.notes:
            f.write("\n## Notes\n\n" + "".join(f"- {n}\n" for n in s.notes))
    print(section)
    for n in s.notes:
        log(f"note: {n}")
    log(f"search took {(time.time() - t0) / 60:.1f} min")
    if a.lock:
        write_section(a.version, section)
        log(f"locked into src/sgemm_tuned.h (commit it): {table[0]}")
        check_locked(a, s.impl, table[0])
    else:
        log(f"not locked (QUICK, FORCE or LOCK=0); proposed section: {a.out}/tuned-section.h")


if __name__ == "__main__":
    main()
