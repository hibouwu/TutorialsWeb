#!/usr/bin/env python3
"""Render all 21 modern runtime-JIT & mechanism heatmaps (.png + .svg) and parameter reports.

Consumes `modern_objectives.csv`, `checkpoint.json`, and `modern_locked.json` produced by
`scripts/modern_heatmap_sweep.py` and writes:
  - 21 `.png` + `.svg` heatmap pairs (`hm01_..` through `hm21_..`) with zero NA cells
  - `MODERN_SEARCH_PARAMETERS.md` & `MODERN_SEARCH_PARAMETERS.csv`
  - `HEATMAP_INDEX.md`

With `--strict-complete`, rejects `--quick` checkpoints, verifies all 21 stages and exact
round/candidate counts, and refuses any NA cell across all 21 heatmaps.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_heatmaps import save_heatmap  # noqa: E402
import modern_heatmap_sweep as MS  # noqa: E402


def expected_stage_specs(quick: bool) -> dict[str, tuple[int, int, list[str]]]:
    sq_1t = ["256", "512"] if quick else MS.SEARCH_SQ_1T
    sq_mt = ["256", "1024"] if quick else MS.SEARCH_SQ_MT
    sup_sz = ["32", "64", "128", "256"] if quick else MS.SUP_CROSS_SIZES
    sk_sz = ["1x256x2048", "4x512x4096"] if quick else MS.SKINNY_SPLITK_SHAPES
    cs_sz = ["4x3072x4096", "16x4096x4096"] if quick else MS.WIDE_COLSUP_SHAPES
    nt_sz = ["2048", "4352"] if quick else MS.BEYOND_L3_SEARCH_SIZES
    rg = 1 if quick else 4
    rc = 2 if quick else 6
    rl = 2 if quick else 8
    return {
        "J1_512_shape_kc": (4 if quick else 36, rg, sq_1t),
        "J1_512_mc_nc": (4 if quick else 36, rg, sq_1t),
        "J1_avx2_shape_kc": (4 if quick else 30, rg, sq_1t),
        "J1_avx2_mc_nc": (4 if quick else 36, rg, sq_1t),
        "J1_sup_crossover": (4, rc, sup_sz),
        "J1_lock_1t": (4, rl, sq_1t),
        "J2_v15_shape_kc_8T_8p0": (4 if quick else 25, rg, sq_mt),
        "J2_v15_shape_kc_16T_8p8": (4 if quick else 25, rg, sq_mt),
        "J2_v15_mc_nc_8T_8p0": (4 if quick else 42, rg, sq_mt),
        "J2_v15_mc_nc_8T_4p4": (4 if quick else 42, rg, sq_mt),
        "J2_v15_mc_nc_16T_8p8": (4 if quick else 42, rg, sq_mt),
        "J2_v16_mc_nc_8T_8p0": (4 if quick else 42, rg, sq_mt),
        "J2_v16_mc_nc_10T_8p2": (4 if quick else 42, rg, sq_mt),
        "J2_v16_mc_nc_16T_8p8": (4 if quick else 42, rg, sq_mt),
        "J2_v16_avx2_shape_kc_16T_8p8": (4 if quick else 20, rg, sq_mt),
        "J2_v16_avx2_mc_nc_16T_8p8": (4 if quick else 42, rg, sq_mt),
        "J2_mt_sup_gate_16T_8p8": (2, rc, sup_sz),
        "J3_v17_splitk": (2 if quick else 5, rc, sk_sz),
        "J3_v17_col_sup": (2 if quick else 6, rc, cs_sz),
        "J3_v18_nt_nc": (4 if quick else 8, rg, nt_sz),
        "J3_lock_mt": (6, rl, sq_mt),
    }


def parse_pos_finite(raw: str, ctx: str) -> float:
    try:
        v = float(raw)
    except Exception:
        sys.exit(f"invalid numeric value {raw!r} in {ctx}")
    if not math.isfinite(v) or v <= 0.0:
        sys.exit(f"non-positive/non-finite value {raw!r} in {ctx}")
    return v


def load_sweep(sweep_dir: Path, strict: bool) -> dict[str, list[dict]]:
    csv_path = sweep_dir / "modern_objectives.csv"
    ckpt_path = sweep_dir / "checkpoint.json"
    if not csv_path.exists() or not ckpt_path.exists():
        sys.exit(f"missing modern_objectives.csv or checkpoint.json in {sweep_dir}")

    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
    is_quick = bool(ckpt.get("quick"))
    if strict and is_quick:
        sys.exit("--strict-complete: sweep was executed with --quick")

    specs = expected_stage_specs(is_quick)
    done = set(ckpt.get("completed_stages", []))
    missing = [s for s in specs if s not in done]
    if missing:
        sys.exit(f"missing stages in checkpoint.json: {missing}")

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            grouped[(r["stage"], r["cand_id"])].append(r)

    by_stage: dict[str, list[dict]] = defaultdict(list)
    for (st, cid), grp in grouped.items():
        if st not in specs:
            sys.exit(f"unexpected stage {st!r} in {csv_path}")
        _, want_r, want_sizes = specs[st]
        seen_r = sorted(int(x["round"]) for x in grp)
        if seen_r != list(range(1, want_r + 1)):
            sys.exit(f"{st} cand {cid} rounds={seen_r} != 1..{want_r}")
        s0 = grp[0]
        vals = [parse_pos_finite(x["objective_gflops"], f"{st}:{cid}:objective") for x in grp]
        sizes = [s for s in s0["sizes"].split(";") if s]
        if sizes != want_sizes:
            sys.exit(f"{st} cand {cid} sizes={sizes} != expected {want_sizes}")
        psz = defaultdict(list)
        obs_set = set()
        for x in grp:
            row_sz = [s for s in x["sizes"].split(";") if s]
            raw_gfs = [g for g in x["per_size_gflops"].split(";") if g != ""]
            if row_sz != want_sizes or len(raw_gfs) != len(want_sizes):
                sys.exit(f"{st} cand {cid} round {x['round']} truncated size vector ({len(raw_gfs)} vs {len(want_sizes)})")
            obs_set.add(x["observed_params"])
            for sz, gv in zip(want_sizes, raw_gfs):
                psz[sz].append(parse_pos_finite(gv, f"{st}:{cid}:N={sz}"))
        by_stage[st].append({
            "stage": st,
            "cand_id": cid,
            "impl": s0["impl"],
            "isa": s0["isa"],
            "topology": s0["topology"],
            "threads": int(s0["threads"]),
            "cpus": s0["cpus"],
            "row_key": s0["row_key"],
            "col_key": s0["col_key"],
            "mr": int(s0["mr"]) if s0["mr"] else 0,
            "nr": int(s0["nr"]) if s0["nr"] else 0,
            "mc": int(s0["mc"]) if s0["mc"] else 0,
            "nc": int(s0["nc"]) if s0["nc"] else 0,
            "kc": int(s0["kc"]) if s0["kc"] else 0,
            "extra": s0["extra"],
            "observed_params": "; ".join(sorted(obs_set)),
            "median_gflops": statistics.median(vals),
            "sizes": sizes,
            "per_size_median": {sz: statistics.median(psz[sz]) for sz in sizes},
            "rounds": len(vals),
        })

    for st, (want_c, _, _) in specs.items():
        got_rows = by_stage.get(st, [])
        if len(got_rows) != want_c:
            sys.exit(f"{st} has {len(got_rows)} candidates, expected {want_c}")
        coords = [(r["row_key"], r["col_key"]) for r in got_rows]
        if len(set(coords)) != len(coords):
            sys.exit(f"{st} has duplicate (row_key, col_key) coordinates: {coords}")
    return by_stage


def emit_shape_kc(
    rows: list[dict], stem: Path, title: str, generated: list[tuple[str, str, int]],
) -> dict:
    shapes = sorted({(r["mr"], r["nr"]) for r in rows}, key=lambda s: (s[1], s[0]))
    kcs = sorted({r["kc"] for r in rows})
    cell = {(r["mr"], r["nr"], r["kc"]): r for r in rows}
    peak = max(r["median_gflops"] for r in rows)
    mat, ann, hi = [], [], []
    best_rc = None
    for i, (mr, nr) in enumerate(shapes):
        rm, ra, rh = [], [], []
        for j, kc in enumerate(kcs):
            v = cell.get((mr, nr, kc))
            if v is None:
                rm.append(math.nan); ra.append("NA"); rh.append(False)
            else:
                g = v["median_gflops"]
                ar_br_ways = ((mr * kc + kc * nr) * 4.0) / 4096.0
                rm.append(g)
                ra.append(f"{g:.1f}\n({ar_br_ways:.1f}w)")
                rh.append(g >= 0.99 * peak)
                if abs(g - peak) < 1e-9:
                    best_rc = (i, j)
        mat.append(rm); ann.append(ra); hi.append(rh)
    na = save_heatmap(
        mat, ann, [f"{m}x{n}" for m, n in shapes], [f"KC={k}" for k in kcs],
        title, "KC (Inner Panel Depth)", "Microkernel Tile (MR x NR)",
        "Median GeoMean GFLOPS", stem, cmap="cividis",
        highlight_mask=hi, best_coord=best_rc,
    )
    generated.append(("ShapeKC", stem.name, na))
    return max(rows, key=lambda r: r["median_gflops"])


def emit_mc_nc(
    rows: list[dict], stem: Path, title: str, generated: list[tuple[str, str, int]],
    vmin: float | None = None, vmax: float | None = None, show_tasks: bool = False,
) -> dict:
    mcs = sorted({r["mc"] for r in rows})
    ncs = sorted({r["nc"] for r in rows})
    cell = {(r["mc"], r["nc"]): r for r in rows}
    peak = max(r["median_gflops"] for r in rows)
    mat, ann, hi = [], [], []
    best_rc = None
    for i, mc in enumerate(mcs):
        rm, ra, rh = [], [], []
        t1024 = math.ceil(1024 / mc)
        for j, nc in enumerate(ncs):
            v = cell.get((mc, nc))
            if v is None:
                rm.append(math.nan); ra.append("NA"); rh.append(False)
            else:
                g = v["median_gflops"]
                rm.append(g)
                ra.append(f"{g:.1f}\n({t1024}t)" if show_tasks else f"{g:.2f}")
                rh.append(g >= 0.99 * peak)
                if abs(g - peak) < 1e-9:
                    best_rc = (i, j)
        mat.append(rm); ann.append(ra); hi.append(rh)
    na = save_heatmap(
        mat, ann, [f"MC={m}" for m in mcs], [f"NC={n}" for n in ncs],
        title, "NC (Shared B Panel Width)", "MC (Per-Thread A Panel Height)",
        "Median GeoMean GFLOPS", stem, cmap="viridis", vmin=vmin, vmax=vmax,
        highlight_mask=hi, best_coord=best_rc,
    )
    generated.append(("MCxNC", stem.name, na))
    plat = [r for r in rows if r["median_gflops"] >= 0.99 * peak]
    best = max(rows, key=lambda r: r["median_gflops"])
    rep = min(plat, key=lambda r: (r["mc"] * r["kc"] + r["kc"] * r["nc"], -r["median_gflops"]))
    pmcs = sorted({r["mc"] for r in plat})
    pncs = sorted({r["nc"] for r in plat})
    return {
        "best": best,
        "rep": rep,
        "mc_range": f"[{pmcs[0]}, {pmcs[-1]}]",
        "nc_range": f"[{pncs[0]}, {pncs[-1]}]",
        "ar_br_ways": ((best["mr"] * best["kc"] + best["kc"] * best["nr"]) * 4.0) / 4096.0,
        "ac_kib": (best["mc"] * best["kc"] * 4.0) / 1024.0,
        "bc_kib": (best["kc"] * best["nc"] * 4.0) / 1024.0,
    }


def emit_cand_by_size(
    rows: list[dict], row_order: list[str], stem: Path, title: str,
    ylabel: str, xlabel: str, generated: list[tuple[str, str, int]],
    cat: str, include_geomean: bool = False, ref_row_key: str | None = None,
    cmap: str = "viridis", rotate_x: int = 20,
) -> None:
    by_rk = {r["row_key"]: r for r in rows}
    ordered = [by_rk[k] for k in row_order if k in by_rk]
    for r in rows:
        if r["row_key"] not in row_order:
            ordered.append(r)
    sizes = ordered[0]["sizes"]
    col_labels = (["GeoMean"] if include_geomean else []) + list(sizes)

    col_peaks = {}
    for j_idx, col in enumerate(col_labels):
        vals = [
            (r["median_gflops"] if (include_geomean and j_idx == 0) else r["per_size_median"][col])
            for r in ordered
        ]
        col_peaks[j_idx] = max(vals) if vals else 0.0

    ref_r = by_rk.get(ref_row_key) if ref_row_key else None
    mat, ann, hi = [], [], []
    best_rc, best_val = None, -1.0
    for i, r in enumerate(ordered):
        rm, ra, rh = [], [], []
        for j, col in enumerate(col_labels):
            g = r["median_gflops"] if (include_geomean and j == 0) else r["per_size_median"][col]
            rm.append(g)
            if ref_r is not None and r["row_key"] != ref_row_key:
                rg = ref_r["median_gflops"] if (include_geomean and j == 0) else ref_r["per_size_median"][col]
                delta = f"\n({g / rg:.2f}x)" if rg > 0 else ""
            else:
                delta = ""
            ra.append(f"{g:.1f}{delta}")
            rh.append(col_peaks[j] > 0 and abs(g - col_peaks[j]) <= 1e-6)
            if g > best_val:
                best_val = g
                best_rc = (i, j)
        mat.append(rm); ann.append(ra); hi.append(rh)

    na = save_heatmap(
        mat, ann, [r["row_key"] for r in ordered], col_labels,
        title, xlabel, ylabel, "Median GFLOPS (Orange = Column Best)",
        stem, cmap=cmap, highlight_mask=hi, best_coord=best_rc, rotate_x=rotate_x,
    )
    generated.append((cat, stem.name, na))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strict-complete", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    by_stage = load_sweep(a.sweep_dir, a.strict_complete)
    generated: list[tuple[str, str, int]] = []
    grid_summaries: list[tuple[str, str, int, dict]] = []

    # ---- Group J1: Single-Core v14 (hm01..hm06) -----------------------------------------
    w_512_sk = emit_shape_kc(
        by_stage["J1_512_shape_kc"], a.out / "hm01_v14_512_shape_kc",
        "v14 (jit_1t AVX-512, 1T): Microkernel Shape x KC Screening", generated,
    )
    s_512_mn = emit_mc_nc(
        by_stage["J1_512_mc_nc"], a.out / "hm02_v14_512_mc_nc",
        f"v14 (jit_1t AVX-512, 1T): MC x NC at {w_512_sk['mr']}x{w_512_sk['nr']}, KC={w_512_sk['kc']}",
        generated,
    )
    grid_summaries.append(("v14 (jit_1t AVX-512)", "1T", 1, s_512_mn))

    w_avx2_sk = emit_shape_kc(
        by_stage["J1_avx2_shape_kc"], a.out / "hm03_v14_avx2_shape_kc",
        "v14 (jit_1t AVX2, 1T): Microkernel Shape x KC Screening", generated,
    )
    s_avx2_mn = emit_mc_nc(
        by_stage["J1_avx2_mc_nc"], a.out / "hm04_v14_avx2_mc_nc",
        f"v14 (jit_1t AVX2, 1T): MC x NC at {w_avx2_sk['mr']}x{w_avx2_sk['nr']}, KC={w_avx2_sk['kc']}",
        generated,
    )
    grid_summaries.append(("v14 (jit_1t AVX2)", "1T", 1, s_avx2_mn))

    emit_cand_by_size(
        by_stage["J1_sup_crossover"],
        ["avx512_SUP_Direct", "avx512_Packed_Loop", "avx2_SUP_Direct", "avx2_Packed_Loop"],
        a.out / "hm05_v14_sup_crossover",
        "v14 (jit_1t, 1T): Unpacked SUP Direct vs 5-Loop Packed Crossover",
        "Execution Path", "Square Matrix Size N", generated, "Crossover", cmap="cividis", rotate_x=0,
    )
    emit_cand_by_size(
        by_stage["J1_lock_1t"],
        ["emp_512", "solver_512", "emp_avx2", "solver_avx2"],
        a.out / "hm06_v14_lock_emp_vs_solver",
        "v14 (jit_1t, 1T, 8 Rounds): Empirical Grid Winner vs Analytical jit_solver Auto",
        "Candidate", "Search Objective & Matrix Size", generated, "LockValidation",
        include_geomean=True, rotate_x=0,
    )

    # ---- Group J2: Multi-Core v15 & v16 Topological Sweeps (hm07..hm17) -----------------
    emit_shape_kc(
        by_stage["J2_v15_shape_kc_8T_8p0"], a.out / "hm07_v15_shape_kc_8T_8p0",
        "v15 (omp_jit_ccd AVX-512) @ 8T_8p0 (Single CCD): Shape x KC", generated,
    )
    emit_shape_kc(
        by_stage["J2_v15_shape_kc_16T_8p8"], a.out / "hm08_v15_shape_kc_16T_8p8",
        "v15 (omp_jit_ccd AVX-512) @ 16T_8p8 (Dual CCD): Shape x KC", generated,
    )

    mt_specs = [
        ("J2_v15_mc_nc_8T_8p0", "hm09_v15_mc_nc_8T_8p0", "v15 (omp_jit_ccd AVX-512)", "8T_8p0", 8),
        ("J2_v15_mc_nc_8T_4p4", "hm10_v15_mc_nc_8T_4p4", "v15 (omp_jit_ccd AVX-512)", "8T_4p4", 8),
        ("J2_v15_mc_nc_16T_8p8", "hm11_v15_mc_nc_16T_8p8", "v15 (omp_jit_ccd AVX-512)", "16T_8p8", 16),
        ("J2_v16_mc_nc_8T_8p0", "hm12_v16_mc_nc_8T_8p0", "v16 (omp_worksteal AVX-512)", "8T_8p0", 8),
        ("J2_v16_mc_nc_10T_8p2", "hm13_v16_mc_nc_10T_8p2", "v16 (omp_worksteal AVX-512)", "10T_8p2", 10),
        ("J2_v16_mc_nc_16T_8p8", "hm14_v16_mc_nc_16T_8p8", "v16 (omp_worksteal AVX-512)", "16T_8p8", 16),
    ]
    tier_bounds = {}
    for thr_tier in (8, 16):
        tvals = [
            r["median_gflops"]
            for st, _, _, _, thr in mt_specs if thr == thr_tier
            for r in by_stage[st]
        ]
        if tvals:
            tier_bounds[thr_tier] = (min(tvals), max(tvals))

    for st, hname, vlabel, topo, thr in mt_specs:
        rows = by_stage[st]
        lo, hi = tier_bounds.get(thr, (None, None))
        r0 = rows[0]
        s_mt = emit_mc_nc(
            rows, a.out / hname,
            f"{vlabel} @ {topo}: MC x NC ({r0['mr']}x{r0['nr']}, KC={r0['kc']})",
            generated, vmin=lo, vmax=hi, show_tasks=True,
        )
        grid_summaries.append((vlabel, topo, thr, s_mt))

    w_v16_avx2_sk = emit_shape_kc(
        by_stage["J2_v16_avx2_shape_kc_16T_8p8"], a.out / "hm15_v16_avx2_shape_kc_16T_8p8",
        "v16 (omp_worksteal AVX2) @ 16T_8p8: Shape x KC", generated,
    )
    s_v16_avx2_mn = emit_mc_nc(
        by_stage["J2_v16_avx2_mc_nc_16T_8p8"], a.out / "hm16_v16_avx2_mc_nc_16T_8p8",
        f"v16 (omp_worksteal AVX2) @ 16T_8p8: MC x NC ({w_v16_avx2_sk['mr']}x{w_v16_avx2_sk['nr']}, KC={w_v16_avx2_sk['kc']})",
        generated, show_tasks=True,
    )
    grid_summaries.append(("v16 (omp_worksteal AVX2)", "16T_8p8", 16, s_v16_avx2_mn))

    emit_cand_by_size(
        by_stage["J2_mt_sup_gate_16T_8p8"],
        ["1T_SUP_Downscale", "16T_Parallel_MT"],
        a.out / "hm17_mt_sup_gate_16T_8p8",
        "v15 (omp_jit_ccd, shared MT SUP gate) @ 16T_8p8: 1T-SUP vs 16-Core Parallel Crossover",
        "Dispatch Mode", "Square Matrix Size N", generated, "Crossover",
        ref_row_key="16T_Parallel_MT", cmap="cividis", rotate_x=0,
    )

    # ---- Group J3: Modern Mechanism Sweeps & MT Lock (hm18..hm21) -----------------------
    sk_rows = sorted(by_stage["J3_v17_splitk"], key=lambda r: int(r["extra"].split("=")[1]))
    emit_cand_by_size(
        sk_rows, [r["row_key"] for r in sk_rows],
        a.out / "hm18_v17_splitk_factor",
        "v17 (omp_brgemm_splitk, 16T): Split-K Factor sk Response Across Skinny Decode Shapes",
        "Split-K Factor", "Matrix Shape (M x N x K)", generated, "Mechanism",
        ref_row_key="sk=1(off)", cmap="viridis", rotate_x=20,
    )

    ckc_rows = sorted(by_stage["J3_v17_col_sup"], key=lambda r: int(r["row_key"].split("=")[1]))
    emit_cand_by_size(
        ckc_rows, [r["row_key"] for r in ckc_rows],
        a.out / "hm19_v17_col_sup_kc",
        "v17 (omp_brgemm_splitk, 16T): Column-SUP Unpacked K-Slice Depth kc_sup",
        "Column-SUP Depth", "Wide-N Matrix Shape (M x N x K)", generated, "Mechanism",
        cmap="cividis", rotate_x=15,
    )

    nt_rows = sorted(
        by_stage["J3_v18_nt_nc"],
        key=lambda r: (0 if r["extra"] == "RegularStore" else 1, r["nc"]),
    )
    emit_cand_by_size(
        nt_rows, [r["row_key"] for r in nt_rows],
        a.out / "hm20_v18_nt_nc_crossover",
        "v18 (omp_prepack_nt, 16T): Regular Store vs Streaming vmovntps x NC_nt Band Width",
        "Store Mode & NC_nt", "Beyond-L3 Square Size N", generated, "Mechanism",
        cmap="viridis", rotate_x=0,
    )

    emit_cand_by_size(
        by_stage["J3_lock_mt"],
        [
            "v15_emp_fixed", "v15_solver_auto",
            "v16_emp_fixed", "v16_solver_auto",
            "v16_avx2_emp_fixed", "v16_avx2_solver_auto",
        ],
        a.out / "hm21_mt_lock_emp_vs_solver",
        "Multi-Core 16T (8 Rounds): Empirical Best Fixed MC vs Adaptive jit_solver Auto",
        "Candidate", "Search Objective & Matrix Size", generated, "LockValidation",
        include_geomean=True, rotate_x=0,
    )

    # ---- Write HEATMAP_INDEX.md ---------------------------------------------------------
    idx_lines = [
        "# Modern Runtime-JIT & Mechanism Heatmaps Index",
        "",
        f"Total modern heatmaps generated: **{len(generated)}** (`.png` + `.svg` pairs)",
        "",
        "| Category | Filename Stem | PNG | SVG | NA Cells |",
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for cat, stem, na in generated:
        idx_lines.append(f"| {cat} | `{stem}` | `{stem}.png` | `{stem}.svg` | {na} NA |")
    (a.out / "HEATMAP_INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    # ---- Write MODERN_SEARCH_PARAMETERS.csv & MODERN_SEARCH_PARAMETERS.md ---------------
    csv_path = a.out / "MODERN_SEARCH_PARAMETERS.csv"
    md_lines = [
        "# Modern Backends (`v14`–`v18`) Parameter Search & Solver Calibration Report",
        "",
        "## 1. 2D Blocking Grid Optima & 1% Plateau Summary",
        "",
        "| Backend (`ISA`) | Topology | Threads | Grid Peak Plan (`observed_params`) | Grid GeoMean (GFLOPS) | 1% Plateau Min-Footprint Rep | 1% MC Range | 1% NC Range | $A_r+B_r$ L1d Ways | $A_c$ (KiB) | $B_c$ (KiB) |",
        "| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow([
            "backend", "topology", "threads", "grid_peak_params", "grid_peak_gflops",
            "plateau_rep_params", "plateau_rep_gflops", "mc_range_1pct", "nc_range_1pct",
            "ar_br_ways", "ac_kib", "bc_kib",
        ])
        for vlabel, topo, thr, sm in grid_summaries:
            b = sm["best"]
            rep = sm["rep"]
            md_lines.append(
                f"| `{vlabel}` | `{topo}` | {thr} | `{b['observed_params']}` | {b['median_gflops']:.2f} | "
                f"`{rep['observed_params']}` | {sm['mc_range']} | {sm['nc_range']} | "
                f"{sm['ar_br_ways']:.2f} / 8 | {sm['ac_kib']:.1f} | {sm['bc_kib']:.1f} |"
            )
            w.writerow([
                vlabel, topo, thr, b["observed_params"], f"{b['median_gflops']:.4f}",
                rep["observed_params"], f"{rep['median_gflops']:.4f}",
                sm["mc_range"], sm["nc_range"], f"{sm['ar_br_ways']:.2f}",
                f"{sm['ac_kib']:.1f}", f"{sm['bc_kib']:.1f}",
            ])

    # Section 2: 8-round Empirical Winner vs Analytical jit_solver Auto comparison
    md_lines.extend([
        "",
        "## 2. 8-Round Head-to-Head Lock Validation: Empirical Fixed Grid Winner vs `jit_solver` Auto",
        "",
        "| Stage | Pair | Empirical Fixed Plan | Empirical GeoMean | `jit_solver` Auto Plan | `jit_solver` GeoMean | Solver vs Empirical $\\Delta$ |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | ---: |",
    ])
    lock_pairs = [
        ("J1_lock_1t", "v14 1T AVX-512", "emp_512", "solver_512"),
        ("J1_lock_1t", "v14 1T AVX2", "emp_avx2", "solver_avx2"),
        ("J3_lock_mt", "v15 16T AVX-512", "v15_emp_fixed", "v15_solver_auto"),
        ("J3_lock_mt", "v16 16T AVX-512", "v16_emp_fixed", "v16_solver_auto"),
        ("J3_lock_mt", "v16 16T AVX2", "v16_avx2_emp_fixed", "v16_avx2_solver_auto"),
    ]
    for st, label, emp_k, sol_k in lock_pairs:
        rmap = {r["row_key"]: r for r in by_stage[st]}
        emp, sol = rmap[emp_k], rmap[sol_k]
        delta = 100.0 * (sol["median_gflops"] / emp["median_gflops"] - 1.0)
        md_lines.append(
            f"| `{st}` | `{label}` | `{emp['observed_params']}` | {emp['median_gflops']:.2f} | "
            f"`{sol['observed_params']}` | **{sol['median_gflops']:.2f}** | `{delta:+.2f}%` |"
        )

    # Section 3: Modern Mechanism Crossover & Parameter Summary
    md_lines.extend(["", "## 3. Modern Mechanism Parameter & Crossover Findings", ""])

    sup_map = {r["row_key"]: r for r in by_stage["J1_sup_crossover"]}
    for isa in ("avx512", "avx2"):
        rs, rp = sup_map[f"{isa}_SUP_Direct"], sup_map[f"{isa}_Packed_Loop"]
        wins = [sz for sz in rs["sizes"] if rs["per_size_median"][sz] >= rp["per_size_median"][sz]]
        md_lines.append(
            f"- **1T `{isa}` SUP Direct vs Packed**: SUP Direct wins on `N in {{{', '.join(wins)}}}` "
            f"(out of `{{{', '.join(rs['sizes'])}}}`)."
        )

    mts_map = {r["row_key"]: r for r in by_stage["J2_mt_sup_gate_16T_8p8"]}
    r1t, r16 = mts_map["1T_SUP_Downscale"], mts_map["16T_Parallel_MT"]
    mt_wins = [sz for sz in r1t["sizes"] if r1t["per_size_median"][sz] >= r16["per_size_median"][sz]]
    max_win = max((int(sz) for sz in mt_wins), default=0)
    md_lines.append(
        f"- **16T 1T-SUP Thread-Downscaling Gate (probed on `omp_jit_ccd`)**: `1T_SUP_Downscale` beats "
        f"16-core fork/barrier on `N in {{{', '.join(mt_wins)}}}` (empirical crossover max winning `N={max_win}` vs default gate `mt_sup_max_n=64`)."
    )

    sk_best_per_sh = []
    for sh in sk_rows[0]["sizes"]:
        best_sk = max(sk_rows, key=lambda r: r["per_size_median"][sh])
        off_g = next(r["per_size_median"][sh] for r in sk_rows if r["row_key"].startswith("sk=1"))
        sk_best_per_sh.append(f"`{sh}` -> `{best_sk['row_key']}` ({best_sk['per_size_median'][sh]:.1f} GFLOPS, {best_sk['per_size_median'][sh]/off_g:.2f}x vs off)")
    md_lines.append("- **v17 Split-K Optimal Factor per Shape**: " + "; ".join(sk_best_per_sh) + ".")

    best_ckc = max(ckc_rows, key=lambda r: r["median_gflops"])
    md_lines.append(
        f"- **v17 Column-SUP Optimal K-Slice Depth**: `{best_ckc['row_key']}` "
        f"(GeoMean **{best_ckc['median_gflops']:.2f} GFLOPS** across `{', '.join(best_ckc['sizes'])}`)."
    )

    best_nt = max([r for r in nt_rows if r["extra"] == "NTStreamStore"], key=lambda r: r["median_gflops"])
    best_reg = max([r for r in nt_rows if r["extra"] == "RegularStore"], key=lambda r: r["median_gflops"])
    nt_delta = 100.0 * (best_nt["median_gflops"] / best_reg["median_gflops"] - 1.0)
    md_lines.append(
        f"- **v18 Beyond-L3 Streaming `vmovntps` vs Regular Store**: Best NT `{best_nt['row_key']}` "
        f"(**{best_nt['median_gflops']:.2f} GFLOPS**) vs Best Regular `{best_reg['row_key']}` "
        f"({best_reg['median_gflops']:.2f} GFLOPS, `{nt_delta:+.2f}%` GeoMean across `{', '.join(best_nt['sizes'])}`)."
    )

    (a.out / "MODERN_SEARCH_PARAMETERS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Generated {len(generated)} modern heatmap pairs (.png+.svg) and reports in {a.out}")

    if a.strict_complete:
        if len(generated) != 21:
            sys.exit(f"--strict-complete: expected 21 heatmaps, generated {len(generated)}")
        bad_na = [(c, s, na) for c, s, na in generated if na > 0]
        if bad_na:
            sys.exit(f"--strict-complete: unexpected NA cells in modern heatmaps: {bad_na}")


if __name__ == "__main__":
    main()
