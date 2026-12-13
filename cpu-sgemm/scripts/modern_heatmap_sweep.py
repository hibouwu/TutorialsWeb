#!/usr/bin/env python3
"""Structured runtime-JIT & modern-mechanism parameter sweep with transactional resume.

Covers all modern pure-C11 backends (v14..v18) with ZERO CMake recompilations per point
by driving runtime plans (`SGEMM_JIT_PLAN`, `SGEMM_JIT_ISA`, `SGEMM_JIT_SUP_MAX`,
`SGEMM_JIT_MT_SUP_MAX`, `SGEMM_SPLITK_FACTOR`, `SGEMM_COL_SUP_KC`, `SGEMM_V18_NC_NT`,
`SGEMM_NT_THRESHOLD_BYTES`) across shuffled forward/reverse independent processes:

  Group J1 (Single-core v14 `jit_1t`):
    - J1_512_shape_kc  : 6 shapes (MR in {3,4,5,6,8,12} x NR=32) x 6 KCs
    - J1_512_mc_nc     : 6 MCs x 6 NCs at winning 1T AVX-512 (MR, NR, KC)
    - J1_avx2_shape_kc : 5 shapes ({4x16, 5x16, 6x16, 4x8, 8x8}) x 6 KCs
    - J1_avx2_mc_nc    : 6 MCs x 6 NCs at winning 1T AVX2 (MR, NR, KC)
    - J1_512_sup / J1_avx2_sup : SUP direct vs Packed crossover on {32..256}
    - J1_lock_1t       : 8-round head-to-head lock (empirical top-2 vs jit_solver auto)

  Group J2 (Multi-core v15 `omp_jit_ccd` & v16 `omp_worksteal`):
    - J2_v15_shape_kc_{8T_8p0,16T_8p8} : 5 shapes ({4,6,8,10,12}x32) x 5 KCs
    - J2_v15_mc_nc_{8T_8p0,8T_4p4,16T_8p8} : 7 MCs ({1,2,3,4,6,8,16}*MR) x 6 NCs
    - J2_v16_mc_nc_{8T_8p0,10T_8p2,16T_8p8} : 7 MCs x 6 NCs (incl. asymmetric 8+2)
    - J2_v16_avx2_shape_kc_16T_8p8 & J2_v16_avx2_mc_nc_16T_8p8 : AVX2 MT sweeps
    - J2_mt_sup_gate_16T_8p8 : 1T-SUP vs 16T-MT crossover on {32..256}

  Group J3 (Modern mechanism sweeps on v17 `omp_brgemm_splitk` & v18 `omp_prepack_nt`):
    - J3_v17_splitk    : sk in {1, 2, 4, 8, 16} across 6 skinny decode shapes
    - J3_v17_col_sup   : kc_sup in {16, 32, 48, 64, 128, 256} across 4 wide-N shapes
    - J3_v18_nt_nc     : NT on vs +nont off x NC_nt in {128, 256, 384, 512} on {2048..5120}
    - J3_lock_mt       : 8-round head-to-head lock (empirical winners vs jit_solver auto)

Defensive guarantees:
  - Strict search vs holdout size disjointness assertion at startup.
  - Every bench invocation verifies `meta.json` (`threads`, `pinned_1to1`, non-fallback `params`,
    and exact frozen plan match when `SGEMM_JIT_PLAN` is specified).
  - Atomic checkpoint commit per stage (`checkpoint.json` + `modern_objectives.csv`).
"""
import argparse
import csv
import json
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

HOLDOUT_1T = {"384", "511", "513", "768", "1023", "1025", "1536"}
HOLDOUT_MT = {"384", "768", "1023", "1025", "1056", "1536", "2560", "3840"}
HOLDOUT_SKINNY_17 = {
    "1x256x4096", "4x256x4096", "1x512x4096",
    "4x512x8192", "32x1024x4096", "4x4096x8192", "16x4096x8192",
}
HOLDOUT_LARGE_18 = {"3840", "4096", "5120", "6144"}

SEARCH_SQ_1T = ["256", "512", "1024", "2048"]
SEARCH_SQ_MT = ["256", "512", "1024", "2048", "3072"]
SUP_CROSS_SIZES = ["32", "48", "64", "80", "96", "112", "128", "160", "192", "256"]
SKINNY_SPLITK_SHAPES = [
    "1x256x2048", "4x256x2048", "1x512x8192",
    "4x512x4096", "8x512x4096", "16x512x4096",
]
WIDE_COLSUP_SHAPES = [
    "4x3072x4096", "8x4096x4096", "16x3072x4096", "16x4096x4096",
]
BEYOND_L3_SEARCH_SIZES = ["2048", "3072", "3584", "4352", "4864", "5632"]

TOPOS = {
    "8T_8p0": (8, "0-7"),
    "8T_4p4": (8, "0-3,8-11"),
    "10T_8p2": (10, "0-7,8-9"),
    "16T_8p8": (16, "0-15"),
}

FIELDS = [
    "stage", "impl", "isa", "topology", "threads", "cpus", "round", "position",
    "cand_id", "row_key", "col_key", "mr", "nr", "mc", "nc", "kc", "extra",
    "observed_params", "objective_gflops", "sizes", "per_size_gflops",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] [modern_sweep] {msg}", flush=True)


def assert_disjoint() -> None:
    bad1 = set(SEARCH_SQ_1T) & HOLDOUT_1T
    bad2 = (set(SEARCH_SQ_MT) | set(BEYOND_L3_SEARCH_SIZES)) & HOLDOUT_MT
    bad3 = (set(SKINNY_SPLITK_SHAPES) | set(WIDE_COLSUP_SHAPES)) & HOLDOUT_SKINNY_17
    bad4 = set(BEYOND_L3_SEARCH_SIZES) & HOLDOUT_LARGE_18
    if bad1 or bad2 or bad3 or bad4:
        sys.exit(
            f"Search/holdout overlap detected: 1T={bad1}, MT={bad2}, "
            f"skinny17={bad3}, large18={bad4}"
        )


def geomean(vals: list[float]) -> float:
    if not vals or any(v <= 0.0 or not math.isfinite(v) for v in vals):
        raise ValueError(f"invalid values for geomean: {vals}")
    return math.exp(statistics.fmean(math.log(v) for v in vals))


def run_bench_point(
    bench_bin: str,
    impl: str,
    cpus: str,
    threads: int,
    sizes: list[str],
    reverse_sizes: bool,
    env_overrides: dict[str, str],
    expected_plan: str | None,
    expected_isa_prefix: str,
    expected_substr: str | None,
    quick: bool,
    timeout_s: int = 300,
) -> tuple[str, float, dict[str, float]]:
    sz_list = list(reversed(sizes)) if reverse_sizes else list(sizes)
    sz_arg = ",".join(sz_list)

    env = dict(os.environ)
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "GOTO_NUM_THREADS", "OPENBLAS_CORETYPE",
              "SGEMM_JIT_PLAN", "SGEMM_JIT_MT_PLAN", "SGEMM_JIT_ISA", "SGEMM_JIT_SUP_MAX",
              "SGEMM_JIT_MT_SUP_MAX", "SGEMM_SPLITK_FACTOR", "SGEMM_COL_SUP_KC",
              "SGEMM_V18_NC_NT", "SGEMM_NT_THRESHOLD_BYTES"):
        env.pop(k, None)
    env["OMP_DYNAMIC"] = "false"
    env["OMP_PLACES"] = "cores"
    env["OMP_PROC_BIND"] = "close"
    env.update(env_overrides)

    reps = "2" if quick else "3"
    max_s = "0.4" if quick else "1.8"
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        csv_p = tp / "sum.csv"
        meta_p = tp / "meta.json"
        cmd = [
            "taskset", "-c", cpus, bench_bin,
            "--impl", impl,
            "--design", "rounds",
            "--blocks", "1",
            "--warmup", "1",
            "--reps", reps,
            "--max-seconds", max_s,
            "--pmu", "off",
            "--sizes", sz_arg,
            "--threads", str(threads),
            "--csv", str(csv_p),
            "--meta", str(meta_p),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                text=True, env=env, start_new_session=True)
        try:
            _, err_txt = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"bench timed out after {timeout_s}s: {' '.join(cmd)}")
        finally:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
        if proc.returncode != 0:
            raise RuntimeError(f"bench failed (rc={proc.returncode}): {err_txt.strip()}")

        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("threads") != threads:
            raise RuntimeError(f"meta threads={meta.get('threads')} != {threads}")
        if meta.get("placement_start", {}).get("kind") != "pinned_1to1":
            raise RuntimeError(f"meta placement != pinned_1to1")

        lab = impl.split(":")[-1]
        obs_params = {c["label"]: c.get("params", "") for c in meta.get("candidates", [])}.get(lab, "")
        if "fallback-scalar" in obs_params:
            raise RuntimeError(f"{impl} degraded to scalar fallback: {obs_params!r}")
        if expected_isa_prefix and not obs_params.startswith(expected_isa_prefix):
            raise RuntimeError(f"{impl} params {obs_params!r} does not start with {expected_isa_prefix!r}")
        if expected_plan is not None and not obs_params.startswith(expected_plan):
            raise RuntimeError(f"{impl} frozen plan mismatch: expected prefix {expected_plan!r}, got {obs_params!r}")
        if expected_substr is not None and expected_substr not in obs_params:
            raise RuntimeError(f"{impl} params {obs_params!r} missing expected token {expected_substr!r}")

        per_sz: dict[str, float] = {}
        for r in csv.DictReader(csv_p.open("r", newline="", encoding="utf-8")):
            if r["label"] == lab:
                gf = float(r["gflops"])
                if not math.isfinite(gf) or gf <= 0.0:
                    raise RuntimeError(f"non-positive gflops={r['gflops']!r} for {impl} N={r['N']}")
                per_sz[r["N"]] = gf

        missing = [s for s in sizes if s not in per_sz]
        if missing:
            raise RuntimeError(f"missing sizes {missing} in bench output for {impl}")
        ordered_vals = [per_sz[s] for s in sizes]
        return obs_params, geomean(ordered_vals), per_sz


class SweepEngine:
    def __init__(self, out_dir: Path, bench_bin: str, core_1t: str, quick: bool, resume: bool):
        self.out_dir = out_dir
        self.bench_bin = bench_bin
        self.core_1t = core_1t
        self.quick = quick
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.stages_dir = self.out_dir / "stages"
        self.stages_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / "modern_objectives.csv"
        self.ckpt_path = self.out_dir / "checkpoint.json"

        if resume and self.ckpt_path.exists():
            self.ckpt = json.loads(self.ckpt_path.read_text(encoding="utf-8"))
            if self.ckpt.get("quick") != quick:
                sys.exit(f"checkpoint quick={self.ckpt.get('quick')} != current quick={quick}")
            self.ckpt.setdefault("stage_specs", {})
            # Drop any completed_stages entry whose atomic stage file is missing
            valid_done = [
                st for st in self.ckpt.get("completed_stages", [])
                if (self.stages_dir / f"{st}.csv").is_file()
            ]
            self.ckpt["completed_stages"] = valid_done
            self._rebuild_master_csv()
            self._save_ckpt()
        else:
            for old_f in self.stages_dir.glob("*.csv*"):
                old_f.unlink()
            self.ckpt = {"quick": quick, "completed_stages": [], "stage_specs": {}, "winners": {}}
            self._rebuild_master_csv()
            self._save_ckpt()

    def _rebuild_master_csv(self) -> None:
        tmp = self.csv_path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as out_f:
            w = csv.DictWriter(out_f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            for st in self.ckpt["completed_stages"]:
                st_file = self.stages_dir / f"{st}.csv"
                with st_file.open("r", newline="", encoding="utf-8") as in_f:
                    for row in csv.DictReader(in_f):
                        w.writerow(row)
        tmp.replace(self.csv_path)

    def _save_ckpt(self) -> None:
        tmp = self.ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.ckpt, indent=2), encoding="utf-8")
        tmp.replace(self.ckpt_path)

    def stage_done(self, stage: str) -> bool:
        return stage in self.ckpt["completed_stages"]

    def run_stage(
        self,
        stage: str,
        cands: list[dict],
        sizes: list[str],
        rounds: int,
        seed_base: int,
    ) -> dict[str, dict]:
        if self.stage_done(stage):
            log(f"{stage}: skipped (already in checkpoint)")
            return self.load_stage_medians(stage)

        log(f"{stage}: running {len(cands)} candidates x {rounds} rounds on sizes={','.join(sizes)}")
        stage_rows = []
        for rnd in range(1, rounds + 1):
            order = list(cands)
            rng = random.Random(seed_base + 1009 * rnd)
            rng.shuffle(order)
            rev = (rnd % 2 == 0)
            for pos, c in enumerate(order, 1):
                obs_p, obj_gf, per_sz = run_bench_point(
                    bench_bin=self.bench_bin,
                    impl=c["impl"],
                    cpus=c["cpus"],
                    threads=c["threads"],
                    sizes=sizes,
                    reverse_sizes=rev,
                    env_overrides=c["env"],
                    expected_plan=c.get("expect_plan"),
                    expected_isa_prefix=c["expect_isa"],
                    expected_substr=c.get("expect_substr"),
                    quick=self.quick,
                )
                stage_rows.append({
                    "stage": stage,
                    "impl": c["impl"],
                    "isa": c["isa"],
                    "topology": c["topology"],
                    "threads": c["threads"],
                    "cpus": c["cpus"],
                    "round": rnd,
                    "position": pos,
                    "cand_id": c["cand_id"],
                    "row_key": c["row_key"],
                    "col_key": c["col_key"],
                    "mr": c.get("mr", ""),
                    "nr": c.get("nr", ""),
                    "mc": c.get("mc", ""),
                    "nc": c.get("nc", ""),
                    "kc": c.get("kc", ""),
                    "extra": c.get("extra", ""),
                    "observed_params": obs_p,
                    "objective_gflops": f"{obj_gf:.4f}",
                    "sizes": ";".join(sizes),
                    "per_size_gflops": ";".join(f"{per_sz[s]:.4f}" for s in sizes),
                })
            log(f"  {stage} round {rnd}/{rounds} complete ({len(order)} runs)")

        st_csv = self.stages_dir / f"{stage}.csv"
        st_tmp = st_csv.with_suffix(".csv.tmp")
        with st_tmp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(stage_rows)
        st_tmp.replace(st_csv)

        if stage not in self.ckpt["completed_stages"]:
            self.ckpt["completed_stages"].append(stage)
        self.ckpt["stage_specs"][stage] = {
            "expected_cands": len(cands),
            "completed_cands": len(cands),
            "rounds": rounds,
            "sizes": list(sizes),
        }
        self._rebuild_master_csv()
        self._save_ckpt()
        return self.load_stage_medians(stage)

    def load_stage_medians(self, stage: str) -> dict[str, dict]:
        by_cand: dict[str, list[dict]] = defaultdict(list)
        with self.csv_path.open("r", newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["stage"] == stage:
                    by_cand[r["cand_id"]].append(r)
        out = {}
        for cid, grp in by_cand.items():
            vals = [float(x["objective_gflops"]) for x in grp]
            s0 = grp[0]
            sizes = s0["sizes"].split(";")
            psz = defaultdict(list)
            for x in grp:
                for sz, gv in zip(sizes, x["per_size_gflops"].split(";")):
                    psz[sz].append(float(gv))
            out[cid] = {
                "cand_id": cid,
                "row_key": s0["row_key"],
                "col_key": s0["col_key"],
                "mr": int(s0["mr"]) if s0["mr"] else 0,
                "nr": int(s0["nr"]) if s0["nr"] else 0,
                "mc": int(s0["mc"]) if s0["mc"] else 0,
                "nc": int(s0["nc"]) if s0["nc"] else 0,
                "kc": int(s0["kc"]) if s0["kc"] else 0,
                "extra": s0["extra"],
                "observed_params": s0["observed_params"],
                "median_gflops": statistics.median(vals),
                "per_size_median": {sz: statistics.median(vs) for sz, vs in psz.items()},
                "rounds": len(vals),
            }
        return out


def make_plan_cand(
    impl: str, isa: str, topo: str, threads: int, cpus: str,
    mr: int, nr: int, mc: int, nc: int, kc: int,
    row_key: str, col_key: str, sup_max: int = 0, extra: str = "",
) -> dict:
    isa_tok = "jit-avx512" if isa == "avx512" else "jit-avx2"
    sup_mr = min(6, 12 // max(1, nr // (16 if isa == "avx512" else 8)))
    plan = f"{isa_tok} {mr}x{nr}/{mc}x{nc}x{kc} sup{sup_mr}x{nr}<={sup_max}"
    return {
        "impl": impl,
        "isa": isa,
        "topology": topo,
        "threads": threads,
        "cpus": cpus,
        "cand_id": f"{impl}_{isa}_{topo}_{mr}x{nr}_{mc}x{nc}x{kc}_sup{sup_max}{extra}",
        "row_key": row_key,
        "col_key": col_key,
        "mr": mr, "nr": nr, "mc": mc, "nc": nc, "kc": kc,
        "extra": extra,
        "env": {"SGEMM_JIT_ISA": isa, "SGEMM_JIT_PLAN": plan},
        "expect_plan": plan,
        "expect_isa": isa_tok,
    }


def mc_multiples(mr: int, targets: list[int]) -> list[int]:
    seen = []
    for t in targets:
        q = max(1, (t + mr // 2) // mr)
        v = q * mr
        if v not in seen:
            seen.append(v)
    while len(seen) < len(targets):
        seen.append(seen[-1] + mr)
    return seen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Output directory for CSV and checkpoint.json")
    ap.add_argument("--bench", default="build/bench", help="Path to compiled bench binary")
    ap.add_argument("--core", default="2", help="Physical core for 1T sweeps")
    ap.add_argument("--quick", action="store_true", help="Fast 1-round smoke grid")
    ap.add_argument("--resume", action="store_true", help="Resume from existing checkpoint.json")
    args = ap.parse_args()

    assert_disjoint()
    eng = SweepEngine(Path(args.out), args.bench, args.core, args.quick, args.resume)

    r_grid = 1 if args.quick else 4
    r_cross = 2 if args.quick else 6
    r_lock = 2 if args.quick else 8

    sq_1t = ["256", "512"] if args.quick else SEARCH_SQ_1T
    sq_mt = ["256", "1024"] if args.quick else SEARCH_SQ_MT
    sup_sz = ["32", "64", "128", "256"] if args.quick else SUP_CROSS_SIZES
    sk_sz = ["1x256x2048", "4x512x4096"] if args.quick else SKINNY_SPLITK_SHAPES
    cs_sz = ["4x3072x4096", "16x4096x4096"] if args.quick else WIDE_COLSUP_SHAPES
    nt_sz = ["2048", "4352"] if args.quick else BEYOND_L3_SEARCH_SIZES

    # ==================== GROUP J1: Single-Core v14 (AVX-512 & AVX2) ====================
    shapes_512_1t = [(4, 32), (8, 32)] if args.quick else [(3, 32), (4, 32), (5, 32), (6, 32), (8, 32), (12, 32)]
    kcs_1t = [512, 768] if args.quick else [256, 384, 512, 640, 768, 1024]
    ncs_1t = [512, 2048] if args.quick else [256, 384, 512, 768, 1024, 2048]

    cands = [
        make_plan_cand("jit_1t", "avx512", "1T", 1, args.core, mr, nr,
                       max(mr, (128 // mr) * mr), 2048, kc, f"{mr}x{nr}", f"KC={kc}")
        for (mr, nr) in shapes_512_1t for kc in kcs_1t
    ]
    res_j1_512_sk = eng.run_stage("J1_512_shape_kc", cands, sq_1t, r_grid, 10100)
    win_512_sk = max(res_j1_512_sk.values(), key=lambda x: x["median_gflops"])

    mcs_512_1t = mc_multiples(win_512_sk["mr"], [64, 128] if args.quick else [32, 64, 96, 128, 192, 256])
    cands = [
        make_plan_cand("jit_1t", "avx512", "1T", 1, args.core,
                       win_512_sk["mr"], win_512_sk["nr"], mc, nc, win_512_sk["kc"],
                       f"MC={mc}", f"NC={nc}")
        for mc in mcs_512_1t for nc in ncs_1t
    ]
    res_j1_512_mn = eng.run_stage("J1_512_mc_nc", cands, sq_1t, r_grid, 10200)
    win_512_1t = max(res_j1_512_mn.values(), key=lambda x: x["median_gflops"])

    shapes_avx2_1t = [(6, 16), (8, 8)] if args.quick else [(4, 16), (5, 16), (6, 16), (4, 8), (8, 8)]
    cands = [
        make_plan_cand("jit_1t", "avx2", "1T", 1, args.core, mr, nr,
                       max(mr, (128 // mr) * mr), 2048, kc, f"{mr}x{nr}", f"KC={kc}")
        for (mr, nr) in shapes_avx2_1t for kc in kcs_1t
    ]
    res_j1_avx2_sk = eng.run_stage("J1_avx2_shape_kc", cands, sq_1t, r_grid, 10300)
    win_avx2_sk = max(res_j1_avx2_sk.values(), key=lambda x: x["median_gflops"])

    mcs_avx2_1t = mc_multiples(win_avx2_sk["mr"], [64, 128] if args.quick else [32, 64, 96, 128, 192, 256])
    cands = [
        make_plan_cand("jit_1t", "avx2", "1T", 1, args.core,
                       win_avx2_sk["mr"], win_avx2_sk["nr"], mc, nc, win_avx2_sk["kc"],
                       f"MC={mc}", f"NC={nc}")
        for mc in mcs_avx2_1t for nc in ncs_1t
    ]
    res_j1_avx2_mn = eng.run_stage("J1_avx2_mc_nc", cands, sq_1t, r_grid, 10400)
    win_avx2_1t = max(res_j1_avx2_mn.values(), key=lambda x: x["median_gflops"])

    # J1 SUP vs Packed crossover on 1T (AVX-512 & AVX2)
    sup_cands = []
    for isa, isa_tok in (("avx512", "jit-avx512"), ("avx2", "jit-avx2")):
        for mode_lab, smax in (("SUP_Direct", "512"), ("Packed_Loop", "0")):
            sup_cands.append({
                "impl": "jit_1t", "isa": isa, "topology": "1T", "threads": 1, "cpus": args.core,
                "cand_id": f"j1_sup_{isa}_{mode_lab}",
                "row_key": f"{isa}_{mode_lab}", "col_key": "crossover",
                "extra": f"sup_max={smax}",
                "env": {"SGEMM_JIT_ISA": isa, "SGEMM_JIT_SUP_MAX": smax},
                "expect_plan": None, "expect_isa": isa_tok,
                "expect_substr": f"<={smax}",
            })
    eng.run_stage("J1_sup_crossover", sup_cands, sup_sz, r_cross, 10500)

    # J1 8-round Lock Check: Empirical Winner vs Analytical jit_solver Auto
    lock_1t_cands = [
        make_plan_cand("jit_1t", "avx512", "1T", 1, args.core,
                       win_512_1t["mr"], win_512_1t["nr"], win_512_1t["mc"],
                       win_512_1t["nc"], win_512_1t["kc"], "emp_512", "lock", sup_max=128),
        {
            "impl": "jit_1t", "isa": "avx512", "topology": "1T", "threads": 1, "cpus": args.core,
            "cand_id": "jit_1t_avx512_solver_auto", "row_key": "solver_512", "col_key": "lock",
            "extra": "solver_auto", "env": {"SGEMM_JIT_ISA": "avx512"},
            "expect_plan": None, "expect_isa": "jit-avx512",
        },
        make_plan_cand("jit_1t", "avx2", "1T", 1, args.core,
                       win_avx2_1t["mr"], win_avx2_1t["nr"], win_avx2_1t["mc"],
                       win_avx2_1t["nc"], win_avx2_1t["kc"], "emp_avx2", "lock", sup_max=128),
        {
            "impl": "jit_1t", "isa": "avx2", "topology": "1T", "threads": 1, "cpus": args.core,
            "cand_id": "jit_1t_avx2_solver_auto", "row_key": "solver_avx2", "col_key": "lock",
            "extra": "solver_auto", "env": {"SGEMM_JIT_ISA": "avx2"},
            "expect_plan": None, "expect_isa": "jit-avx2",
        },
    ]
    res_lock_1t = eng.run_stage("J1_lock_1t", lock_1t_cands, sq_1t, r_lock, 10600)

    # ==================== GROUP J2: Multi-Core v15 & v16 Topological Sweeps ====================
    shapes_512_mt = [(4, 32), (8, 32)] if args.quick else [(4, 32), (6, 32), (8, 32), (10, 32), (12, 32)]
    kcs_mt = [256, 384] if args.quick else [128, 192, 256, 384, 512]
    ncs_mt = [512, 1536] if args.quick else [256, 384, 512, 768, 1024, 1536]

    mt_shape_winners = {}
    for topo in ("8T_8p0", "16T_8p8"):
        thr, cpus = TOPOS[topo]
        cands = [
            make_plan_cand("omp_jit_ccd", "avx512", topo, thr, cpus,
                           mr, nr, 2 * mr, 1536, kc, f"{mr}x{nr}", f"KC={kc}", sup_max=64)
            for (mr, nr) in shapes_512_mt for kc in kcs_mt
        ]
        res = eng.run_stage(f"J2_v15_shape_kc_{topo}", cands, sq_mt, r_grid, 20100 + thr)
        mt_shape_winners[topo] = max(res.values(), key=lambda x: x["median_gflops"])

    mt_mc_mults = [1, 2] if args.quick else [1, 2, 3, 4, 6, 8, 16]
    mt_grid_winners = {}
    for topo in ("8T_8p0", "8T_4p4", "16T_8p8"):
        thr, cpus = TOPOS[topo]
        ref_sk = mt_shape_winners["16T_8p8"] if topo != "8T_8p0" else mt_shape_winners["8T_8p0"]
        mr_w, nr_w, kc_w = ref_sk["mr"], ref_sk["nr"], ref_sk["kc"]
        cands = [
            make_plan_cand("omp_jit_ccd", "avx512", topo, thr, cpus,
                           mr_w, nr_w, m_mul * mr_w, nc, kc_w,
                           f"MC={m_mul * mr_w}", f"NC={nc}", sup_max=64)
            for m_mul in mt_mc_mults for nc in ncs_mt
        ]
        res = eng.run_stage(f"J2_v15_mc_nc_{topo}", cands, sq_mt, r_grid, 20200 + len(topo))
        mt_grid_winners[("omp_jit_ccd", topo)] = max(res.values(), key=lambda x: x["median_gflops"])

    for topo in ("8T_8p0", "10T_8p2", "16T_8p8"):
        thr, cpus = TOPOS[topo]
        ref_sk = mt_shape_winners["16T_8p8"] if topo != "8T_8p0" else mt_shape_winners["8T_8p0"]
        mr_w, nr_w, kc_w = ref_sk["mr"], ref_sk["nr"], ref_sk["kc"]
        cands = [
            make_plan_cand("omp_worksteal", "avx512", topo, thr, cpus,
                           mr_w, nr_w, m_mul * mr_w, nc, kc_w,
                           f"MC={m_mul * mr_w}", f"NC={nc}", sup_max=64)
            for m_mul in mt_mc_mults for nc in ncs_mt
        ]
        res = eng.run_stage(f"J2_v16_mc_nc_{topo}", cands, sq_mt, r_grid, 20300 + thr)
        mt_grid_winners[("omp_worksteal", topo)] = max(res.values(), key=lambda x: x["median_gflops"])

    # AVX2 Multi-Core v16 sweep on 16T_8p8
    shapes_avx2_mt = [(6, 16), (8, 8)] if args.quick else [(4, 16), (5, 16), (6, 16), (8, 8)]
    thr16, cpus16 = TOPOS["16T_8p8"]
    cands = [
        make_plan_cand("omp_worksteal", "avx2", "16T_8p8", thr16, cpus16,
                       mr, nr, 2 * mr, 1536, kc, f"{mr}x{nr}", f"KC={kc}", sup_max=64)
        for (mr, nr) in shapes_avx2_mt for kc in kcs_mt
    ]
    res_avx2_mt_sk = eng.run_stage("J2_v16_avx2_shape_kc_16T_8p8", cands, sq_mt, r_grid, 20400)
    win_avx2_mt_sk = max(res_avx2_mt_sk.values(), key=lambda x: x["median_gflops"])

    cands = [
        make_plan_cand("omp_worksteal", "avx2", "16T_8p8", thr16, cpus16,
                       win_avx2_mt_sk["mr"], win_avx2_mt_sk["nr"],
                       m_mul * win_avx2_mt_sk["mr"], nc, win_avx2_mt_sk["kc"],
                       f"MC={m_mul * win_avx2_mt_sk['mr']}", f"NC={nc}", sup_max=64)
        for m_mul in mt_mc_mults for nc in ncs_mt
    ]
    res_avx2_mt_mn = eng.run_stage("J2_v16_avx2_mc_nc_16T_8p8", cands, sq_mt, r_grid, 20500)
    mt_grid_winners[("omp_worksteal_avx2", "16T_8p8")] = max(res_avx2_mt_mn.values(), key=lambda x: x["median_gflops"])

    # 16T 1T-SUP downscale gate crossover on {32..256}
    mt_sup_cands = [
        {
            "impl": "omp_jit_ccd", "isa": "avx512", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": f"j2_mtsup_{mode_lab}",
            "row_key": mode_lab, "col_key": "crossover",
            "extra": f"mt_sup={ms}",
            "env": {"SGEMM_JIT_ISA": "avx512", "SGEMM_JIT_SUP_MAX": "256", "SGEMM_JIT_MT_SUP_MAX": ms},
            "expect_plan": None, "expect_isa": "jit-avx512",
            "expect_substr": f"mtsup<={ms}",
        }
        for mode_lab, ms in (("1T_SUP_Downscale", "256"), ("16T_Parallel_MT", "0"))
    ]
    eng.run_stage("J2_mt_sup_gate_16T_8p8", mt_sup_cands, sup_sz, r_cross, 20600)

    # ==================== GROUP J3: v17 & v18 Modern Mechanism Sweeps ====================
    sk_factors = [1, 4] if args.quick else [1, 2, 4, 8, 16]
    sk_cands = [
        {
            "impl": "omp_brgemm_splitk", "isa": "avx512", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": f"j3_v17_sk{sk}",
            "row_key": f"sk={sk}" + ("(off)" if sk == 1 else ""),
            "col_key": "splitk",
            "extra": f"sk={sk}",
            "env": {"SGEMM_JIT_ISA": "avx512", "SGEMM_SPLITK_FACTOR": str(sk)},
            "expect_plan": None, "expect_isa": "jit-avx512",
            "expect_substr": f"sk={sk},",
        }
        for sk in sk_factors
    ]
    eng.run_stage("J3_v17_splitk", sk_cands, sk_sz, r_cross, 30100)

    ckc_vals = [32, 128] if args.quick else [16, 32, 48, 64, 128, 256]
    ckc_cands = [
        {
            "impl": "omp_brgemm_splitk", "isa": "avx512", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": f"j3_v17_colkc{ckc}",
            "row_key": f"kc_sup={ckc}",
            "col_key": "col_sup",
            "extra": f"sk=1,colkc={ckc}",
            "env": {"SGEMM_JIT_ISA": "avx512", "SGEMM_SPLITK_FACTOR": "1", "SGEMM_COL_SUP_KC": str(ckc)},
            "expect_plan": None, "expect_isa": "jit-avx512",
            "expect_substr": f"sk=1,colkc={ckc}",
        }
        for ckc in ckc_vals
    ]
    eng.run_stage("J3_v17_col_sup", ckc_cands, cs_sz, r_cross, 30200)

    ncnt_vals = [256, 512] if args.quick else [128, 256, 384, 512]
    nt_cands = []
    # Both RegularStore (+nont) and NTStreamStore share identical SGEMM_NT_THRESHOLD_BYTES=1048576 (1M)
    # so both sides execute the identical full-K serpentine NC_nt schedule across all N>=2048,
    # isolating the pure microarchitectural effect of vmovntps vs regular store.
    for impl_spec, mode_tag in (
        ("omp_prepack_nt+nont:v18_nont", "RegularStore"),
        ("omp_prepack_nt:v18_nt", "NTStreamStore"),
    ):
        for ncnt in ncnt_vals:
            nt_cands.append({
                "impl": impl_spec, "isa": "avx512", "topology": "16T_8p8",
                "threads": thr16, "cpus": cpus16,
                "cand_id": f"j3_v18_{mode_tag}_ncnt{ncnt}",
                "row_key": f"{mode_tag}_NC{ncnt}",
                "col_key": f"NC_nt={ncnt}",
                "nc": ncnt,
                "extra": mode_tag,
                "env": {
                    "SGEMM_JIT_ISA": "avx512",
                    "SGEMM_NT_THRESHOLD_BYTES": "1048576",
                    "SGEMM_V18_NC_NT": str(ncnt),
                },
                "expect_plan": None, "expect_isa": "jit-avx512",
                "expect_substr": f"nt>=1M+ncnt={ncnt}",
            })
    eng.run_stage("J3_v18_nt_nc", nt_cands, nt_sz, r_grid, 30300)

    # J3 8-round MT Lock Check: Empirical Grid Winner vs Analytical Adaptive Solver
    w15_16 = mt_grid_winners[("omp_jit_ccd", "16T_8p8")]
    w16_16 = mt_grid_winners[("omp_worksteal", "16T_8p8")]
    w16_avx2 = mt_grid_winners[("omp_worksteal_avx2", "16T_8p8")]
    lock_mt_cands = [
        make_plan_cand("omp_jit_ccd", "avx512", "16T_8p8", thr16, cpus16,
                       w15_16["mr"], w15_16["nr"], w15_16["mc"], w15_16["nc"], w15_16["kc"],
                       "v15_emp_fixed", "lock_mt", sup_max=64),
        {
            "impl": "omp_jit_ccd", "isa": "avx512", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": "v15_16t_solver_auto", "row_key": "v15_solver_auto", "col_key": "lock_mt",
            "extra": "solver_auto", "env": {"SGEMM_JIT_ISA": "avx512"},
            "expect_plan": None, "expect_isa": "jit-avx512",
        },
        make_plan_cand("omp_worksteal", "avx512", "16T_8p8", thr16, cpus16,
                       w16_16["mr"], w16_16["nr"], w16_16["mc"], w16_16["nc"], w16_16["kc"],
                       "v16_emp_fixed", "lock_mt", sup_max=64),
        {
            "impl": "omp_worksteal", "isa": "avx512", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": "v16_16t_solver_auto", "row_key": "v16_solver_auto", "col_key": "lock_mt",
            "extra": "solver_auto", "env": {"SGEMM_JIT_ISA": "avx512"},
            "expect_plan": None, "expect_isa": "jit-avx512",
        },
        make_plan_cand("omp_worksteal", "avx2", "16T_8p8", thr16, cpus16,
                       w16_avx2["mr"], w16_avx2["nr"], w16_avx2["mc"], w16_avx2["nc"], w16_avx2["kc"],
                       "v16_avx2_emp_fixed", "lock_mt", sup_max=64),
        {
            "impl": "omp_worksteal", "isa": "avx2", "topology": "16T_8p8",
            "threads": thr16, "cpus": cpus16,
            "cand_id": "v16_16t_avx2_solver_auto", "row_key": "v16_avx2_solver_auto", "col_key": "lock_mt",
            "extra": "solver_auto", "env": {"SGEMM_JIT_ISA": "avx2"},
            "expect_plan": None, "expect_isa": "jit-avx2",
        },
    ]
    res_lock_mt = eng.run_stage("J3_lock_mt", lock_mt_cands, sq_mt, r_lock, 30400)

    summary_json = {
        "quick": args.quick,
        "1t_avx512_emp": win_512_1t,
        "1t_avx2_emp": win_avx2_1t,
        "1t_lock": res_lock_1t,
        "mt_shape_winners": mt_shape_winners,
        "mt_grid_winners": {f"{k[0]}@{k[1]}": v for k, v in mt_grid_winners.items()},
        "mt_lock": res_lock_mt,
    }
    (Path(args.out) / "modern_locked.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    log(f"completed all 21 modern sweep stages -> {Path(args.out) / 'modern_locked.json'}")


if __name__ == "__main__":
    main()
