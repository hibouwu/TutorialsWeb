#!/usr/bin/env python3
"""Per-technique parameter search (docs/EXPERIMENT_PLAN.md §3); run through experiments/search.sh.

Stages (a stage is skipped when the version has nothing for it):
  A  shape screening: every candidate shape with 5 blockings (6 for 8x32) from the L1d
     set-associativity and L1 DTLB model (stage_a_blockings), plus the source default, the
     locked values (if any) and the previous version's locked values (PREV_VERSION)
  B  blocking refinement (v2/v2b/v3: the BS grid instead): hill climbing in batches of mc +-25 %,
     one and two grid steps up and down in nc and kc, and diagonal (mc, kc) steps around the
     current best of each kept shape, which is re-measured in the same batch as its anchor; at
     most 4 batches
  C  prefetch distances and switches, one at a time from c0, the best end point of the climb
     in its final batch; c0 itself and the all-off prefetch point are re-measured in the same
     batch, so every switch is judged against c0 measured alongside it
  D  the finalists, all from one batch (C, else the final B batch): c0 plus the next best of
     that batch, 3 in all; re-measured together over D_ROUNDS rounds; the highest median wins
Every candidate is its own build with all of this version's macros given as -D flags, checked
with verify before it is timed. A round runs every candidate of the stage once, in a shuffled
order, each in a new process over all search sizes (forward order in odd rounds, reverse in
even ones). A process's objective is the geometric mean GFLOPS over the sizes; a candidate's
score in a batch is the median over its rounds there. Candidates are only ever ranked against
others of the same batch, and only with a finite objective in every planned round: a missing
round drops a candidate from the ranking, or stops the search if it is an anchor, c0, stage C's
all-off point or in D.
"""
import argparse
import csv
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

L1 = 32 * 1024
L1_WAYS = 8          # 32 KiB 8-way L1d: one way = 64 sets x 64 B = 4 KiB
DTLB_AC_PAGES = 54   # A_c budget: 0.75 of the 72-entry 4K L1 DTLB (ppn-blas BlockedSizeCherche §4.2)
KC_GRID = [64, 96, 128, 160, 192, 224, 256, 288, 320, 384, 448, 512, 640, 768, 1024]
NC_GRID = [256, 384, 480, 512, 640, 768, 1024, 1536, 2048]   # multiples of 32: any nr in {8, 16, 32}
# v2, v2b and v3, each searched on its own. Up to the largest search size: BS=2048 is no blocking
# at any search size (the unblocked loop order with the block bounds known at compile time), so
# the grid always has both ends.
BS_GRID = [16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]
GRIDS = {"bs": BS_GRID, "kc": KC_GRID, "nc": NC_GRID}
AVX2_SHAPES = [(8, 8), (12, 8), (13, 8), (4, 16), (5, 16), (6, 16)]       # ppn-blas 6 AVX2 shapes
AVX512_SHAPES = [
    (4, 16), (8, 16), (14, 16), (16, 16), (18, 16), (20, 16), (24, 16),
    (4, 32), (6, 32), (8, 32), (10, 32), (12, 32),
]                                                                          # ppn-blas 11 + 24x16
SWITCH_VALUES = {"pfa": range(5), "pfb": range(5), "pka": range(3), "pkb": range(3),
                 "pfc": range(2), "fence": range(2)}
PF = ("pfa", "pfb", "pka", "pkb", "pfc")
MACRO = {"bs": "BS", "mr": "MR", "nr": "NR", "mc": "MC", "nc": "NC", "kc": "KC",
         "pfa": "PREFETCH_A_LINES", "pfb": "PREFETCH_B_LINES", "pka": "PACK_A_LINES",
         "pkb": "PACK_B_ROWS", "pfc": "PREFETCH_C", "fence": "SCHEDULE_FENCE"}
SHORT = {m: s for s, m in MACRO.items()}
PREV_VERSION = {"v5": "v4", "v6": "v5", "v7": "v6", "v9": "v8"}  # v9 takes only a 12x32 v8 lock

# version: implementation, source file, vector lanes (0: BS kernel), shapes, searched switches.
# v4-v6 stay at 8x8 (Scheme B) without schedule fence; v7 introduces shape expansion + fence.
# v9's assembly handles 12x32 only.
VERSIONS = {
    "v2": ("blocked_scalar", "v2_blocked.c", 0, None, ()),
    "v2b": ("blocked_autovec", "v2b_blocked_autovec.c", 0, None, ()),
    "v3": ("avx2_8x8", "v3_avx2_8x8.c", 0, None, ()),
    "v4": ("avx2_gotoblas_pack", "v4_avx2_gotoblas_pack.c", 8, [(8, 8)], ()),
    "v5": ("avx2_unroll", "v5_avx2_unroll.c", 8, [(8, 8)], ()),
    "v6": ("avx2_prefetch", "v6_avx2_prefetch.c", 8, [(8, 8)], PF),
    "v7": ("avx2_params_tuned", "v7_avx2_params_tuned.c", 8, AVX2_SHAPES, PF + ("fence",)),
    "v8": ("avx512_params_tuned", "v8_avx512_params_tuned.c", 16, AVX512_SHAPES, PF + ("fence",)),
    "v9": ("avx512_asm", "v9_avx512_asm.c", 16, [(12, 32)], PF),
    "v10": ("omp_ic", "v10_omp_ic.c", 16, AVX512_SHAPES, PF + ("fence",)),
    "v11": ("omp_shared_b", "v11_omp_shared_b.c", 16, AVX512_SHAPES, PF + ("fence",)),
    "v12": ("omp_ic_jr", "v12_omp_ic_jr.c", 16, AVX512_SHAPES, PF + ("fence",)),
    "v13": ("omp_ccd", "v13_omp_ccd.c", 16, AVX512_SHAPES, PF + ("fence",)),
}


def ver_key(v):
    m = re.fullmatch(r"v(\d+)([a-z]?)", v)
    return (int(m[1]), m[2])


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def source_defaults(v, src):
    """The #ifndef-guarded defaults of version v (macros SGEMM_<V>_*) in its source file."""
    mv = v.upper()
    text = Path("src", src).read_text()
    found = re.findall(rf"#ifndef SGEMM_{mv}_(\w+)\n#define SGEMM_{mv}_\1 (\d+)", text)
    return {SHORT[m]: int(x) for m, x in found if m in SHORT}


def cpp_section_macros(text, mv):
    """Return {MACRO_NAME: value_str} defined by the C preprocessor for SGEMM_<MV>_*."""
    r = subprocess.run(["cc", "-E", "-dM", "-x", "c", "-"], input=text,
                       text=True, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"src/sgemm_tuned.h: C preprocessor failed: {r.stderr.strip()}")
    prefix = f"SGEMM_{mv}_"
    out = {}
    for line in r.stdout.splitlines():
        if line.startswith("#define "):
            parts = line[8:].split(None, 1)
            name = parts[0]
            if name.startswith(prefix) or name.split("(", 1)[0].startswith(prefix):
                out[name] = parts[1].strip() if len(parts) > 1 else ""
    return out


def locked_values(v):
    """Version v's locked values from its section in src/sgemm_tuned.h, or None if it has none.
    Stops the caller if the section names another implementation (an old lock such as
    `BEGIN v2: blocked` for today's blocked_scalar), lacks one of v's parameters, or holds values
    v cannot take, including a shape outside v's search space (a 6x16 lock for the 8x8 v4-v6).
    The section must match what Search.section() writes AND cross-check identically against the C
    preprocessor output (catching #if 0 around sections, stray #define, or #undef)."""
    impl, src, lanes, shapes, _ = VERSIONS[v]
    text = Path("src/sgemm_tuned.h").read_text()
    mv = v.upper()
    cpp = cpp_section_macros(text, mv)
    n = len(re.findall(rf"/\* BEGIN {v}:", text))
    if n == 0:
        if cpp:
            sys.exit(f"src/sgemm_tuned.h: defines {sorted(cpp)} without a '/* BEGIN {v}: ... */' section")
        return None
    if n > 1:
        sys.exit(f"src/sgemm_tuned.h: {n} sections for {v}; keep one (or search {v} again)")
    m = re.search(rf"/\* BEGIN {v}: ([^;\s]+);.*?\*/(.*?)/\* END {v} \*/", text, re.S)
    if not m:
        sys.exit(f"src/sgemm_tuned.h: the {v} section is malformed (expected "
                 f"'/* BEGIN {v}: {impl}; ... */' ... '/* END {v} */')")
    if m[1] != impl:
        sys.exit(f"src/sgemm_tuned.h: the {v} section is for '{m[1]}', but {v} is now '{impl}': "
                 f"remove the section (or search {v} again)")
    # The body: per parameter exactly "#ifndef M", "#define M <decimal>", "#endif", nothing
    # else. Any other line (#if 0, #undef, a comment, an octal 0100, a repeated macro) could
    # make the C preprocessor use a value other than the one read here.
    need = set(source_defaults(v, src))
    lines = [x.strip() for x in m[2].strip().splitlines() if x.strip()]
    if len(lines) % 3:
        sys.exit(f"src/sgemm_tuned.h: the {v} section body has {len(lines)} lines, not groups of "
                 f"'#ifndef SGEMM_{mv}_<NAME>' / '#define SGEMM_{mv}_<NAME> <decimal>' / '#endif'")
    found = {}
    for i in range(0, len(lines), 3):
        g = re.fullmatch(rf"#ifndef (SGEMM_{mv}_([A-Z0-9_]+))", lines[i])
        d = g and re.fullmatch(rf"#define {g[1]} (0|[1-9][0-9]*)", lines[i + 1])
        if not d or lines[i + 2] != "#endif":
            sys.exit(f"src/sgemm_tuned.h: the {v} section has {lines[i:i + 3]}, not "
                     f"'#ifndef SGEMM_{mv}_<NAME>' / '#define SGEMM_{mv}_<NAME> <decimal>' / '#endif'")
        k = SHORT.get(g[2])
        if k not in need:
            sys.exit(f"src/sgemm_tuned.h: the {v} section defines {g[1]}, which is not a {v} parameter")
        if k in found:
            sys.exit(f"src/sgemm_tuned.h: the {v} section defines {g[1]} twice "
                     f"({found[k]}, then {d[1]}); the C preprocessor keeps the first")
        found[k] = int(d[1])
    bad = [f"missing {sorted(need - set(found))}"] if need - set(found) else []
    bad = bad or problems(found, lanes) + (
        [f"shape {found['mr']}x{found['nr']} is outside {v}'s shapes {shapes}"]
        if shapes and (found["mr"], found["nr"]) not in shapes else [])
    if bad:
        sys.exit(f"src/sgemm_tuned.h: the {v} section cannot be used: {'; '.join(bad)}")
    expected_cpp = {f"SGEMM_{mv}_{MACRO[k]}": str(val) for k, val in found.items()}
    if cpp != expected_cpp:
        sys.exit(f"src/sgemm_tuned.h: {v} section does not match C preprocessor output "
                 f"(got {cpp}, expected {expected_cpp}; check #if 0 / #undef / stray #define)")
    return found


def params_str(v, c):
    """The string the kernel exports for the `params` column (src/runtime.h)."""
    k = ver_key(v)[0]
    if "bs" in c:
        return f"BS={c['bs']}"
    s = f"{c['mr']}x{c['nr']}/{c['mc']}x{c['nc']}x{c['kc']}"
    if k >= 6:
        s += "".join(f" {p}={c[p]}" for p in PF)
    if "fence" in c:
        s += f" fence={c['fence']}"
    return s


def round_to(x, m):
    return max(m, int(x) // m * m)


def problems(c, lanes):
    """Why parameter set c (any subset of MACRO's keys) cannot be built for a kernel with `lanes`
    vector lanes, per the kernels' static asserts and the packing (empty: it can)."""
    out = [f"{p}={c[p]} is outside 1..46340" for p in ("bs", "mc", "nc", "kc")
           if p in c and not 0 < c[p] <= 46340]
    if "mr" in c and not 0 < c["mr"] <= 32:
        out.append(f"mr={c['mr']} is outside 1..32")
    if "nr" in c and c["nr"] not in (lanes, 2 * lanes):
        out.append(f"nr={c['nr']} is not {lanes} or {2 * lanes} (the vector lanes or twice that)")
    if {"mc", "mr"} <= set(c) and c["mr"] > 0 and c["mc"] % c["mr"]:
        out.append(f"mc={c['mc']} is not a multiple of mr={c['mr']}")
    if {"nc", "nr"} <= set(c) and c["nr"] > 0 and c["nc"] % c["nr"]:
        out.append(f"nc={c['nc']} is not a multiple of nr={c['nr']}")
    out += [f"{p}={c[p]} is outside 0..4 (256 B prefetch padding)" for p in ("pfa", "pfb")
            if p in c and not 0 <= c[p] <= 4]
    out += [f"{p}={c[p]} is negative" for p in ("pka", "pkb") if p in c and c[p] < 0]
    out += [f"{p}={c[p]} is not 0 or 1" for p in ("pfc", "fence") if p in c and c[p] not in (0, 1)]
    return out


def valid(c, lanes):
    return not problems(c, lanes)


def stage_a_blockings(mr, nr):
    """5 (mc, nc, kc) per shape (6 for 8x32): 2x2 L1d/L1-DTLB seeds plus a large-KC/NC seed.
    Analytical 2x2 from ppn-blas (BlockedSizeCherche.md §4-§5, GotoBLASAVX512.md §3.3-§3.4):
    - kc: (1) BLIS centre with 1 way reserved for C_r and c_ar ways for A_r; (2) largest grid kc
      satisfying total-capacity coarse filter A_r+B_r <= 7 ways and B_r <= 6 ways. Clamped to (2);
      if they coincide, take the next lower grid kc so both probes are distinct.
    - mc (rounded down to a multiple of mr; empirical bounds 48..192 rows): (1) |A_c| <= 96 KiB
      with max(3 mr, 48) to max(3 mr, 64) rows; (2) |A_c| <= 54 nominal 4K pages (216 KiB), at most
      max(8 mr, 192) rows and >= lo + 2 mr. nc: 768 below kc=192, else 512.
    - Plus (round_to(128, mr), 2048, 768) so 4 Stage B batches reach high KC/NC square regimes,
      and (32, 512, 160) for 8x32 (ppn-blas single-thread AVX-512 reference)."""
    way = L1 // L1_WAYS
    c_ar = max(1, int((L1_WAYS - 1) // (1 + nr / mr)))
    centre = min(KC_GRID, key=lambda k: abs(k - c_ar * way / (4 * mr)))
    feas = [kc for kc in KC_GRID
            if (mr + nr) * kc * 4 <= (L1_WAYS - 1) * way and kc * nr * 4 <= (L1_WAYS - 2) * way]
    if len(feas) < 2:
        raise ValueError(f"need >= 2 L1d-feasible kc points for {mr}x{nr}, got {feas}")
    cap = feas[-1]
    centre = min(centre, cap)
    if centre == cap:
        centre = KC_GRID[KC_GRID.index(cap) - 1]
    out = []
    for kc in sorted({centre, cap}):
        rows_min = -(-max(3 * mr, 48) // mr) * mr                    # rounded up
        lo = max(round_to(min(max(3 * mr, 64), 96 * 1024 / (4 * kc)), mr), rows_min)
        hi = max(round_to(min(DTLB_AC_PAGES * 4096 / (4 * kc), max(8 * mr, 192)), mr), lo + 2 * mr)
        nc = 768 if kc < 192 else 512
        out += [(lo, nc, kc), (hi, nc, kc)]
    out.append((round_to(128, mr), 2048, 768))
    if (mr, nr) == (8, 32):
        out.append((32, 512, 160))
    return list(dict.fromkeys(out))


def neighbours(c):
    """mc +-~25 % (a multiple of mr, at least mr); nc and kc one and two grid steps up and down
    (two steps let 4 batches reach the high nc/kc plateau); diagonal (mc, kc) steps, one kc grid
    step up and down, keeping mc*kc ~ const."""
    out = []
    step = max(c["mr"], round(0.25 * c["mc"] / c["mr"]) * c["mr"])
    for mc in (c["mc"] - step, c["mc"] + step):
        out.append(dict(c, mc=mc))
    for grid, p in ((NC_GRID, "nc"), (KC_GRID, "kc")):
        g = sorted(set(grid) | {c[p]})
        i = g.index(c[p])
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < len(g):
                out.append(dict(c, **{p: g[j]}))
    kg = sorted(set(KC_GRID) | {c["kc"]})
    ki = kg.index(c["kc"])
    for j in (ki - 1, ki + 1):
        if 0 <= j < len(kg):
            kc_new = kg[j]
            mc_new = round_to(c["mc"] * c["kc"] / kc_new, c["mr"])
            out.append(dict(c, mc=mc_new, kc=kc_new))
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
        prev = PREV_VERSION.get(self.v)
        self.prev_locked = locked_values(prev) if prev else None
        self.cands = {}      # params string -> candidate dict
        self.binary = {}     # params string -> build directory, or None if it failed
        self.scores = {}     # params string -> {stage: [objective per round]}
        (self.out / "runs").mkdir(parents=True, exist_ok=True)
        self.cand_csv = csv.writer(open(self.out / "candidates.csv", "w", newline=""))
        self.cand_csv.writerow(["params", "stage", "flags", "build", "verify"])
        self.obj_csv = csv.writer(open(self.out / "objectives.csv", "w", newline=""))
        self.obj_csv.writerow(["stage", "round", "position", "params", "objective_gflops",
                               "min_freq_ratio"] + [f"gflops_{n}" for n in self.sizes])
        self.notes = []

    # ---- building -----------------------------------------------------------------------
    def flags(self, c):
        mv = self.v.upper()
        return " ".join(f"-DSGEMM_{mv}_{MACRO[p]}={c[p]}" for p in sorted(c))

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
        if sorted(g) != sorted(self.sizes) or not all(math.isfinite(x) and x > 0 for x in g.values()):
            self.notes.append(f"incomplete or non-finite GFLOPS {g}: {tag} {key} (bench.log)")
            log(f"BAD RESULT {tag} {key}")
            return None
        obj = math.exp(statistics.fmean(math.log(g[n]) for n in self.sizes))
        fr = [float(r["freq_ratio"]) for r in rows if r["freq_ratio"] not in ("", "nan")]
        min_fr = min(fr) if fr else float("nan")
        if fr and min_fr < 0.99:
            self.notes.append(f"frequency ratio {min_fr:.3f} < 0.99: {tag} {key}")
        self.obj_csv.writerow([stage, rnd, pos, key, f"{obj:.4f}", f"{min_fr:.4f}"] +
                              [f"{g[n]:.4f}" for n in self.sizes])
        return obj

    def measure(self, stage, keys, rounds, required=()):
        """Measure one batch: `rounds` rounds over `keys`. Returns the candidates with a finite
        objective in every round, best first by their median in this batch; the others are
        left out of the ranking. A candidate in `required` (a stage-B anchor, the stage-C start
        point, every stage-D finalist) that fails to build, verify or complete a round stops
        the search instead."""
        keys = list(dict.fromkeys(keys))
        for k in keys:
            if k not in self.binary:
                self.build(k, stage)
        lost = [k for k in required if not self.binary.get(k)]
        if lost:
            sys.exit(f"stage {stage}: required candidate(s) {lost} failed to build or verify")
        keys = [k for k in keys if self.binary[k]]
        if not keys:
            sys.exit(f"stage {stage}: no candidate built and verified")
        log(f"stage {stage}: {len(keys)} candidates x {rounds} rounds")
        for k in keys:
            self.scores.setdefault(k, {})[stage] = []
        for rnd in range(1, rounds + 1):
            order = keys[:]
            self.rng.shuffle(order)
            for pos, k in enumerate(order):
                obj = self.run_process(k, stage, rnd, pos)
                if obj is not None:
                    self.scores[k][stage].append(obj)
                elif k in required:
                    sys.exit(f"stage {stage}: no valid result for required candidate {k} in round "
                             f"{rnd}/{rounds}; aborting (nothing is locked)")
            log(f"stage {stage}: round {rnd}/{rounds} done")
        table = [k for k in keys if len(self.scores[k][stage]) == rounds]
        for k in keys:
            if k not in table:
                self.notes.append(f"stage {stage}: {k} left out of the ranking "
                                  f"({len(self.scores[k][stage])}/{rounds} valid rounds)")
        if not table:
            sys.exit(f"stage {stage}: no candidate completed all {rounds} rounds")
        table.sort(key=lambda k: -self.score(k, stage))
        self.report(stage, table)
        return table

    def score(self, k, stage):
        """Median objective of candidate k in the batch `stage`."""
        xs = self.scores[k].get(stage, [])
        return statistics.median(xs) if xs else float("-inf")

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
        """Register candidate c and return its key, or None if this version cannot take it
        (invalid parameters, or a shape outside the version's search space, e.g. a 6x16 seed
        for the 8x8-only v4-v6)."""
        if not valid(c, self.lanes):
            return None
        if self.shapes and (c["mr"], c["nr"]) not in self.shapes:
            return None
        k = params_str(self.v, c)
        self.cands.setdefault(k, c)
        return k

    def base_candidates(self):
        out = [self.add(dict(self.default))]
        if self.locked:
            out.append(self.add(dict(self.default, **self.locked)))
        if self.prev_locked:
            inherited = {**self.default,
                         **{k: v for k, v in self.prev_locked.items()
                            if k in self.default and (k not in SWITCH_VALUES or k in self.switches)}}
            out.append(self.add(inherited))
            if all(p in self.switches for p in PF):
                out.append(self.add({**inherited, **{p: 0 for p in PF}}))
        return [k for k in dict.fromkeys(out) if k]

    def run(self):
        a = self.a
        cap = (lambda ks: ks[:3]) if a.quick else (lambda ks: ks)
        with open(self.out / "results.md", "w") as f:
            f.write(f"# Search {self.v} ({self.impl})\n\nsizes {a.sizes}; objective: geometric "
                    f"mean GFLOPS; score: median over rounds; seed {a.seed}; bench {a.bench_args}\n"
                    f"source default: `{params_str(self.v, self.default)}`; locked before: "
                    f"`{params_str(self.v, dict(self.default, **self.locked)) if self.locked else '-'}`\n")
        c0 = None   # stage-C start point: the best end point of the climb (BS versions: none)
        if self.lanes == 0:                                   # v2, v2b, v3: BS grid only
            keys = self.base_candidates() + [self.add(dict(self.default, bs=b)) for b in BS_GRID]
            last = self.measure("B", cap(keys), a.rounds)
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
            # Stage B: coordinate hill climbing, at most 4 batches, from each kept shape's stage-A
            # best. Each batch re-measures the current best of every kept shape (the anchors)
            # together with its unmeasured neighbours, so "a neighbour beats the anchor" is decided
            # within one batch and never against a score from an earlier batch. A shape moves to
            # its best neighbour only if that neighbour beats the anchor in the same batch; the
            # climb stops when no shape moves, or when no shape has an unmeasured neighbour.
            shape_of = lambda k: (self.cands[k]["mr"], self.cands[k]["nr"])  # noqa: E731
            cur = {shape_of(k): k for k in kept}
            last = table   # the latest batch that measured every current end point together
            max_b_iters = 1 if a.quick else 4
            for b_iter in range(1, max_b_iters + 1):
                fresh = [n for k in cur.values() for n in map(self.add, neighbours(self.cands[k]))
                         if n and n not in self.scores]
                fresh = list(dict.fromkeys(fresh))
                if not fresh:
                    break
                stage = "B" if b_iter == 1 else f"B{b_iter}"
                anchors = list(cur.values())
                batch = self.measure(stage, cap(anchors + fresh), a.rounds, required=anchors)
                last = batch
                moved = False
                for sh, anchor in cur.items():
                    best = next(k for k in batch if shape_of(k) == sh)   # batch: best first
                    if best != anchor and self.score(best, stage) > self.score(anchor, stage):
                        cur[sh] = best
                        moved = True
                if not moved:
                    break
            # Every end point was measured in `last`; c0 is the best of them there.
            c0 = next(k for k in last if k in cur.values())
            if self.switches:
                # One batch: c0 itself, the all-off prefetch point, then one switch at a time,
                # all re-measured here even if an earlier batch measured them.
                c = self.cands[c0]
                keys = [c0]
                pf_off = self.add({**c, **{p: 0 for p in PF}}) if all(p in c for p in PF) else None
                keys.append(pf_off)
                for p in self.switches:
                    if p == "fence" and c["nr"] == self.lanes:
                        continue          # a single vector group: the fence emits no code
                    for x in SWITCH_VALUES[p]:
                        if x != c[p]:
                            keys.append(self.add(dict(c, **{p: x})))
                keys = [k for k in dict.fromkeys(keys) if k]
                if len(keys) > 1:
                    # c0 and the all-off point (if it is in the batch) must complete every round.
                    c_keys = cap(keys)
                    req = [k for k in dict.fromkeys([c0, pf_off]) if k and k in c_keys]
                    last = self.measure("C", c_keys, a.rounds, required=req)
        # D finalists come from a single batch (C, else the final B batch; BS versions: B), never
        # from medians of different batches: c0 first, then the best of that batch.
        n = 2 if a.quick else 3
        top = ([c0] if c0 else []) + [k for k in last if k != c0]
        top = top[:n]
        table = self.measure("D", top, a.d_rounds, required=top)
        win = self.cands[table[0]]
        for p, grid in GRIDS.items():
            if p not in win:
                continue
            if p == "bs" and win[p] == grid[-1]:
                self.notes.append(f"winner BS={win[p]}: no blocking at any search size")
            elif win[p] in (grid[0], grid[-1]):
                self.notes.append(f"winner at the {'lower' if win[p] == grid[0] else 'upper'} end of "
                                  f"the {p} grid ({win[p]}): the optimum may lie outside it")
        return table

    def section(self, table):
        win, s1 = table[0], self.score(table[0], "D")
        c = self.cands[win]
        mv = self.v.upper()
        lines = [f"/* BEGIN {self.v}: {self.impl}; experiments/search.sh {time.strftime('%Y-%m-%d')}, "
                 f"{self.out}", f" * `{win}`: {s1:.2f} GFLOPS (geometric mean over N={self.a.sizes}, "
                 f"median of {len(self.scores[win]['D'])} processes)"]
        if len(table) > 1:
            s2 = self.score(table[1], "D")
            lines.append(f" * runner-up `{table[1]}`: {s2:.2f} ({100 * (s2 / s1 - 1):+.2f}%)")
        lines[-1] += " */"
        for p in sorted(c):
            m = f"SGEMM_{mv}_{MACRO[p]}"
            lines += [f"#ifndef {m}", f"#define {m} {c[p]}", "#endif"]
        lines.append(f"/* END {self.v} */")
        return "\n".join(lines) + "\n"


def write_section(v, section):
    """Atomically replace version v's section in src/sgemm_tuned.h (keeping .bak), or insert in order."""
    p = Path("src/sgemm_tuned.h")
    text = p.read_text(encoding="utf-8")
    p.with_name("sgemm_tuned.h.bak").write_text(text, encoding="utf-8")
    pat = re.compile(rf"/\* BEGIN {v}:.*?/\* END {v} \*/\n", re.S)
    if pat.search(text):
        new_text = pat.sub(lambda _: section, text)
    else:
        later = [m.start() for m in re.finditer(r"^/\* BEGIN (v\d+[a-z]?):", text, re.M)
                 if ver_key(m[1]) > ver_key(v)]
        at = later[0] if later else text.rindex("#endif")
        new_text = text[:at] + section + "\n" + text[at:]
    tmp = p.with_name("sgemm_tuned.h.tmp")
    tmp.write_text(new_text, encoding="utf-8")
    os.replace(tmp, p)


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
    sc_versions = sorted([v for v in VERSIONS if ver_key(v)[0] < 10], key=ver_key)
    ap.add_argument("version", choices=sc_versions)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", required=True, help="scratch directory for candidate builds")
    ap.add_argument("--core", default="2")
    ap.add_argument("--sizes", default="128,256,512,1024,2048")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--d-rounds", type=int, default=8)
    ap.add_argument("--bench-args", default="--blocks 1 --warmup 2 --reps 10 --max-seconds 30")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--quick", action="store_true", help="smoke test: at most 3 candidates a stage")
    ap.add_argument("--lock", action="store_true", help="write the winner into src/sgemm_tuned.h")
    a = ap.parse_args()
    # Before any output: rounds alternate forward and reverse size order, so a formal run needs
    # a positive even count of each (QUICK smoke tests may use 1); 0 rounds would rank nothing.
    for name, r in (("--rounds", a.rounds), ("--d-rounds", a.d_rounds)):
        if r < 1:
            ap.error(f"{name} must be a positive integer, got {r}")
        if r % 2 and not a.quick:
            ap.error(f"{name} must be even outside --quick (forward and reverse size orders "
                     f"alternate), got {r}")
    if a.seed is None:
        a.seed = random.SystemRandom().randrange(2**31)
    s = Search(a)
    t0 = time.time()
    table = s.run()
    section = s.section(table)
    (Path(a.out) / "tuned-section.h").write_text(section)
    win = s.cands[table[0]]
    with open(Path(a.out) / "results.md", "a") as f:
        f.write(f"\n## Winner\n\n```c\n{section}```\n")
        if "bs" not in win:   # nominal working sets (n floats: n / 256 KiB, n / 1024 nominal 4K pages)
            ar, br = win["mr"] * win["kc"], win["kc"] * win["nr"]
            ac, bc = win["mc"] * win["kc"], win["kc"] * win["nc"]
            f.write(f"\nNominal working set: A_r {ar / 256:.1f} KiB, B_r {br / 256:.1f} KiB, "
                    f"A_r+B_r {(ar + br) / 256:.1f} KiB (L1d {L1 // 1024} KiB, {L1_WAYS}-way); "
                    f"A_c {ac / 256:.1f} KiB ({math.ceil(ac / 1024)} nominal 4K pages); "
                    f"B_c {bc / 256:.1f} KiB ({math.ceil(bc / 1024)} nominal 4K pages)\n")
        if s.notes:
            f.write("\n## Notes\n\n" + "".join(f"- {n}\n" for n in s.notes))
    print(section)
    for n in s.notes:
        log(f"note: {n}")
    log(f"search took {(time.time() - t0) / 60:.1f} min")
    if a.lock:
        tuned_path = Path("src/sgemm_tuned.h")
        prev_text = tuned_path.read_text()
        try:
            write_section(a.version, section)
            log(f"locked into src/sgemm_tuned.h (commit it): {table[0]}")
            check_locked(a, s.impl, table[0])
        except BaseException:
            tuned_path.write_text(prev_text)
            log("restored src/sgemm_tuned.h after verification failure; rebuilding build/")
            # build/ may hold binaries built with the rejected values: rebuild from the restored header.
            r = subprocess.run(["cmake", "--build", "build", "-j"], stdout=subprocess.DEVNULL)
            log("build/ rebuilt with the restored header" if r.returncode == 0
                else f"WARNING: rebuilding build/ failed (exit {r.returncode}); rebuild it by hand")
            raise
    else:
        log(f"not locked (QUICK, FORCE or LOCK=0); proposed section: {a.out}/tuned-section.h")


if __name__ == "__main__":
    main()
