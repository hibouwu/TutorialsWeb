#!/usr/bin/env python3
"""Generate all 43 ppn-blas-style heatmaps (.png + .svg) and FINAL_TUNED_PARAMETERS.{md,csv}.

Strictness & anti-confounding guarantees:
  - 1% plateau is computed strictly within a single coherent factorial batch (B_slice for 1T,
    MB_<ver>_<topo> for MT), never mixing cross-batch medians.
  - Strict winner comes exclusively from the 8-round Stage D / Stage MD finalist batch.
  - With --strict-complete, verifies checkpoint manifests (rejects --quick), exact round counts,
    full matrix dimensions (no dropped rows/cols), no fallback across stages, and 43/43 outputs.
"""
import argparse
import csv
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search as S  # noqa: E402


def read_objectives(csv_path: Path) -> list[dict]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate_stage(rows: list[dict], expected_rounds: dict[str, int] | None = None,
                    strict: bool = False) -> dict[tuple[str, str, str, str], dict]:
    """Group objective rows by (stage, version, topology, params) and compute round medians."""
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in rows:
        grouped[(r["stage"], r["version"], r["topology"], r["params"])].append(r)

    out = {}
    for (st, ver, topo, params), grp in grouped.items():
        if strict and expected_rounds is not None and st in expected_rounds:
            want_r = expected_rounds[st]
            seen_r = sorted(int(x["round"]) for x in grp)
            if seen_r != list(range(1, want_r + 1)):
                sys.exit(f"--strict-complete: {ver} {st} `{params}` has rounds {seen_r} != 1..{want_r}")

        vals = [float(x["objective_gflops"]) for x in grp]
        sample = grp[0]
        sizes = sample["sizes"].split(";") if sample.get("sizes") else []
        per_size = defaultdict(list)
        for x in grp:
            if x.get("per_size_gflops"):
                for sz, gv in zip(sizes, x["per_size_gflops"].split(";")):
                    per_size[sz].append(float(gv))
        out[(st, ver, topo, params)] = {
            "stage": st,
            "version": ver,
            "topology": topo,
            "threads": int(sample["threads"]) if sample.get("threads") else 1,
            "cpus": sample.get("cpus", ""),
            "params": params,
            "mr": int(sample["mr"]) if sample.get("mr") else None,
            "nr": int(sample["nr"]) if sample.get("nr") else None,
            "mc": int(sample["mc"]) if sample.get("mc") else None,
            "nc": int(sample["nc"]) if sample.get("nc") else None,
            "kc": int(sample["kc"]) if sample.get("kc") else None,
            "pfa": int(sample["pfa"]) if sample["pfa"] != "" else None,
            "pfb": int(sample["pfb"]) if sample["pfb"] != "" else None,
            "pka": int(sample["pka"]) if sample["pka"] != "" else None,
            "pkb": int(sample["pkb"]) if sample["pkb"] != "" else None,
            "pfc": int(sample["pfc"]) if sample["pfc"] != "" else None,
            "fence": int(sample["fence"]) if sample["fence"] != "" else None,
            "median_gflops": statistics.median(vals),
            "per_size_median": {sz: statistics.median(vs) for sz, vs in per_size.items()},
            "rounds": len(vals),
        }
    return out


def save_heatmap(
    matrix: list[list[float]],
    annotations: list[list[str]],
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    out_stem: Path,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    highlight_mask: list[list[bool]] | None = None,
    best_coord: tuple[int, int] | None = None,
    rotate_x: int = 0,
    dpi: int = 180,
) -> int:
    nrows = max(1, len(row_labels))
    ncols = max(1, len(col_labels))
    height = max(4.2, 0.72 * nrows + 1.8)
    width = max(6.2, 1.15 * ncols + 2.6)
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)

    finite_vals = [v for row in matrix for v in row if not math.isnan(v)]
    lo = vmin if vmin is not None else (min(finite_vals) if finite_vals else 0.0)
    hi = vmax if vmax is not None else (max(finite_vals) if finite_vals else 1.0)
    if hi <= lo:
        hi = lo + 1.0

    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(color="#e5e7eb")
    img = ax.imshow(matrix, aspect="auto", cmap=cm, vmin=lo, vmax=hi)
    cbar = fig.colorbar(img, ax=ax)
    cbar.set_label(cbar_label)

    ax.set_xticks(range(len(col_labels)))
    ax.set_xticklabels(col_labels, rotation=rotate_x, ha="right" if rotate_x else "center", fontsize=8)
    ax.set_yticks(range(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)

    denom = hi - lo
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            txt = annotations[i][j]
            if math.isnan(val):
                color = "#4b5563"
            else:
                norm = (val - lo) / denom
                color = "white" if norm < 0.42 else "black"
            weight = "bold" if best_coord == (i, j) else "normal"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=7, fontweight=weight)
            if highlight_mask and highlight_mask[i][j]:
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor="#f59e0b", linewidth=1.3))
            if best_coord == (i, j):
                ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96,
                                       fill=False, edgecolor="#ef4444", linewidth=2.2))

    na_count = sum(1 for row in matrix for v in row if math.isnan(v))
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".png"), dpi=dpi)
    fig.savefig(out_stem.with_suffix(".svg"))
    plt.close(fig)
    return na_count


def emit_h1_shape_1t(ver: str, stage_a_agg: dict, out_dir: Path,
                     generated: list[tuple[str, str, int]], strict: bool) -> None:
    shapes = sorted({(v["mr"], v["nr"]) for v in stage_a_agg.values()}, key=lambda s: (s[1], s[0]))
    sizes = sorted({int(sz) for v in stage_a_agg.values() for sz in v["per_size_median"]})
    if strict:
        want_shapes = 6 if ver == "v7" else 12
        if len(shapes) != want_shapes or len(sizes) != 7:
            sys.exit(f"--strict-complete: {ver} Stage A has {len(shapes)} shapes (want {want_shapes}) x {len(sizes)} sizes (want 7)")
    shape_labels = [f"{mr}x{nr}" for mr, nr in shapes]
    size_labels = [f"N={n}" for n in sizes]

    abs_mat, abs_ann, rel_mat, rel_ann = [], [], [], []
    for n in sizes:
        sn = str(n)
        row_best = []
        for sh in shapes:
            cands = [v["per_size_median"][sn] for v in stage_a_agg.values()
                     if (v["mr"], v["nr"]) == sh and sn in v["per_size_median"]]
            row_best.append(max(cands) if cands else math.nan)
        finite = [x for x in row_best if not math.isnan(x)]
        best_n = max(finite) if finite else math.nan
        abs_mat.append(row_best)
        abs_ann.append([f"{x:.1f}" if not math.isnan(x) else "NA" for x in row_best])
        rel_row = [100.0 * x / best_n if (not math.isnan(x) and best_n > 0) else math.nan for x in row_best]
        rel_mat.append(rel_row)
        rel_ann.append([f"{x:.1f}%" if not math.isnan(x) else "NA" for x in rel_row])

    stem_rel = out_dir / f"h1_{ver}_shape_relative"
    na1 = save_heatmap(
        rel_mat, rel_ann, size_labels, shape_labels,
        f"{ver.upper()} Stage A Shape Screening: Relative to Row Best (%)",
        "Microkernel Shape (MR x NR)", "Matrix Size", "Median GFLOPS vs Row Best (%)",
        stem_rel, cmap="cividis", rotate_x=25,
    )
    generated.append(("H1", stem_rel.name, na1))

    stem_abs = out_dir / f"h1_{ver}_shape_absolute"
    na2 = save_heatmap(
        abs_mat, abs_ann, size_labels, shape_labels,
        f"{ver.upper()} Stage A Shape Screening: Absolute Throughput (GFLOPS)",
        "Microkernel Shape (MR x NR)", "Matrix Size", "Best Median GFLOPS",
        stem_abs, cmap="cividis", rotate_x=25,
    )
    generated.append(("H1", stem_abs.name, na2))


def emit_h2_3d_slices(ver: str, sh_tag: str, bgrid_rows: list[dict], bslice_rows: list[dict],
                      out_dir: Path, generated: list[tuple[str, str, int]], strict: bool) -> None:
    if not bgrid_rows:
        sys.exit(f"missing B_grid rows for {ver} {sh_tag}")
    if strict and not bslice_rows:
        sys.exit(f"--strict-complete: missing B_slice rows for {ver} {sh_tag}")

    # 1. KC x MC (reduced over best NC)
    km_best = {}
    for v in bgrid_rows:
        key = (v["mc"], v["kc"])
        if key not in km_best or v["median_gflops"] > km_best[key]["median_gflops"]:
            km_best[key] = v
    mcs = sorted({v["mc"] for v in bgrid_rows})
    kcs = sorted({v["kc"] for v in bgrid_rows})
    if strict:
        want_kc = 5 if ver in ("v6", "v9") else 6
        if len(kcs) != want_kc or len(mcs) != 5:
            sys.exit(f"--strict-complete: {ver} ({sh_tag}) KCxMC shape={len(mcs)}x{len(kcs)}, expected 5x{want_kc}")

    km_mat, km_ann = [], []
    best_km, best_km_val = None, -1.0
    for i, mc in enumerate(mcs):
        rm, ra = [], []
        for j, kc in enumerate(kcs):
            v = km_best.get((mc, kc))
            if v is None:
                rm.append(math.nan); ra.append("NA")
            else:
                g = v["median_gflops"]
                rm.append(g); ra.append(f"{g:.2f}\nNc={v['nc']}")
                if g > best_km_val:
                    best_km_val = g; best_km = (i, j)
        km_mat.append(rm); km_ann.append(ra)
    stem_km = out_dir / f"h2_{ver}_{sh_tag}_kc_mc"
    na_km = save_heatmap(
        km_mat, km_ann, [str(x) for x in mcs], [str(x) for x in kcs],
        f"{ver.upper()} ({sh_tag}) Blocking Plateau: KC x MC (Best over NC)",
        "KC", "MC", "Median GeoMean GFLOPS", stem_km, cmap="viridis", best_coord=best_km,
    )
    generated.append(("H2", stem_km.name, na_km))

    # 2. KC x NC (reduced over best MC)
    kn_best = {}
    for v in bgrid_rows:
        key = (v["nc"], v["kc"])
        if key not in kn_best or v["median_gflops"] > kn_best[key]["median_gflops"]:
            kn_best[key] = v
    ncs = sorted({v["nc"] for v in bgrid_rows})
    if strict and len(ncs) != 3:
        sys.exit(f"--strict-complete: {ver} ({sh_tag}) has {len(ncs)} NCs in B_grid, expected 3")

    kn_mat, kn_ann = [], []
    best_kn, best_kn_val = None, -1.0
    for i, nc in enumerate(ncs):
        rm, ra = [], []
        for j, kc in enumerate(kcs):
            v = kn_best.get((nc, kc))
            if v is None:
                rm.append(math.nan); ra.append("NA")
            else:
                g = v["median_gflops"]
                rm.append(g); ra.append(f"{g:.2f}\nMc={v['mc']}")
                if g > best_kn_val:
                    best_kn_val = g; best_kn = (i, j)
        kn_mat.append(rm); kn_ann.append(ra)
    stem_kn = out_dir / f"h2_{ver}_{sh_tag}_kc_nc"
    na_kn = save_heatmap(
        kn_mat, kn_ann, [str(x) for x in ncs], [str(x) for x in kcs],
        f"{ver.upper()} ({sh_tag}) Blocking Plateau: KC x NC (Best over MC)",
        "KC", "NC", "Median GeoMean GFLOPS", stem_kn, cmap="viridis", best_coord=best_kn,
    )
    generated.append(("H2", stem_kn.name, na_kn))

    # 3. MC x NC slice at optimal KC*
    slice_src = bslice_rows if bslice_rows else bgrid_rows
    kc_star = slice_src[0]["kc"]
    smcs = sorted({v["mc"] for v in slice_src})
    sncs = sorted({v["nc"] for v in slice_src})
    if strict and (len(smcs) != 6 or len(sncs) != 6 or any(v["kc"] != kc_star for v in slice_src)):
        sys.exit(f"--strict-complete: {ver} ({sh_tag}) B_slice shape={len(smcs)}x{len(sncs)}, expected 6x6 single KC")
    mn_map = {(v["mc"], v["nc"]): v for v in slice_src}
    peak_mn = max(v["median_gflops"] for v in slice_src)
    mn_mat, mn_ann, mn_hi = [], [], []
    best_mn = None
    for i, mc in enumerate(smcs):
        rm, ra, rh = [], [], []
        for j, nc in enumerate(sncs):
            v = mn_map.get((mc, nc))
            if v is None:
                rm.append(math.nan); ra.append("NA"); rh.append(False)
            else:
                g = v["median_gflops"]
                rm.append(g); ra.append(f"{g:.2f}")
                rh.append(g >= 0.99 * peak_mn)
                if abs(g - peak_mn) < 1e-9:
                    best_mn = (i, j)
        mn_mat.append(rm); mn_ann.append(ra); mn_hi.append(rh)
    stem_mn = out_dir / f"h2_{ver}_{sh_tag}_mc_nc"
    na_mn = save_heatmap(
        mn_mat, mn_ann, [str(x) for x in smcs], [str(x) for x in sncs],
        f"{ver.upper()} ({sh_tag}) Slice at KC={kc_star}: MC x NC (Orange: 1% Batch Plateau)",
        "NC", "MC", "Median GeoMean GFLOPS", stem_mn, cmap="viridis",
        highlight_mask=mn_hi, best_coord=best_mn,
    )
    generated.append(("H2", stem_mn.name, na_mn))


def emit_h3_prefetch(ver: str, pf_rows: list[dict], out_dir: Path,
                     generated: list[tuple[str, str, int]], strict: bool) -> None:
    if not pf_rows:
        if strict:
            sys.exit(f"--strict-complete: missing C_pf rows for {ver}")
        return
    mode_counts: dict[tuple, int] = defaultdict(int)
    for v in pf_rows:
        mode_counts[(v["pka"], v["pkb"], v["pfc"], v["fence"])] += 1
    dom_tail = max(mode_counts, key=lambda t: mode_counts[t])
    by_pfa_pfb = {
        (v["pfa"], v["pfb"]): v
        for v in pf_rows
        if (v["pka"], v["pkb"], v["pfc"], v["fence"]) == dom_tail
    }
    if strict and len(by_pfa_pfb) != 25:
        sys.exit(f"--strict-complete: {ver} C_pf 5x5 slice has {len(by_pfa_pfb)} cells != 25")

    ref00 = by_pfa_pfb.get((0, 0), {}).get("median_gflops")
    peak = max(v["median_gflops"] for v in by_pfa_pfb.values())
    mat, ann = [], []
    best_rc = None
    for i in range(5):
        rm, ra = [], []
        for j in range(5):
            v = by_pfa_pfb.get((i, j))
            if v is None:
                rm.append(math.nan); ra.append("NA")
            else:
                g = v["median_gflops"]
                rm.append(g)
                delta = f"\n({100 * (g / ref00 - 1):+.1f}%)" if ref00 else ""
                ra.append(f"{g:.2f}{delta}")
                if abs(g - peak) < 1e-9:
                    best_rc = (i, j)
        mat.append(rm); ann.append(ra)
    stem = out_dir / f"h3_{ver}_prefetch_pfa_pfb"
    na_pf = save_heatmap(
        mat, ann, [f"pfa={i}" for i in range(5)], [f"pfb={j}" for j in range(5)],
        f"{ver.upper()} Software Prefetch Response Surface (pfa x pfb)",
        "PREFETCH_B_LINES (pfb)", "PREFETCH_A_LINES (pfa)", "Median GeoMean GFLOPS",
        stem, cmap="cividis", best_coord=best_rc,
    )
    generated.append(("H3", stem.name, na_pf))


def plateau_summary(coherent_batch_rows: list[dict], strict_winner: dict, batch_label: str) -> dict:
    """Compute strict winner (Stage D/MD) plus 1% plateau strictly inside ONE coherent batch."""
    grid_best = max(coherent_batch_rows, key=lambda r: r["median_gflops"])
    peak = grid_best["median_gflops"]
    plat = [r for r in coherent_batch_rows if r["median_gflops"] >= 0.99 * peak]
    rep = min(plat, key=lambda r: (r["mc"] * r["kc"] + r["kc"] * r["nc"], -r["median_gflops"]))
    mcs = sorted({r["mc"] for r in plat})
    ncs = sorted({r["nc"] for r in plat})
    kcs = sorted({r["kc"] for r in plat})

    ar_kib = (strict_winner["mr"] * strict_winner["kc"] * 4) / 1024.0
    br_kib = (strict_winner["kc"] * strict_winner["nr"] * 4) / 1024.0
    ac_kib = (strict_winner["mc"] * strict_winner["kc"] * 4) / 1024.0
    bc_kib = (strict_winner["kc"] * strict_winner["nc"] * 4) / 1024.0
    ac_pages = math.ceil((strict_winner["mc"] * strict_winner["kc"]) / 1024.0)
    return {
        "strict": strict_winner,
        "grid_best": grid_best,
        "batch_label": batch_label,
        "rep": rep,
        "mc_range": f"[{mcs[0]}, {mcs[-1]}]",
        "nc_range": f"[{ncs[0]}, {ncs[-1]}]",
        "kc_range": f"[{kcs[0]}, {kcs[-1]}]",
        "ar_br_ways": (ar_kib + br_kib) / 4.0,
        "ac_kib": ac_kib,
        "ac_pages": ac_pages,
        "bc_kib": bc_kib,
    }


def check_checkpoint_strict(vdir: Path, label: str, required_stages: list[str] | None = None) -> dict[str, int]:
    ckpt_file = vdir / "checkpoint.json"
    if not ckpt_file.exists():
        sys.exit(f"--strict-complete: missing checkpoint.json in {vdir} ({label})")
    data = json.loads(ckpt_file.read_text(encoding="utf-8"))
    if data.get("manifest", {}).get("quick"):
        sys.exit(f"--strict-complete: {label} was produced under --quick")
    specs = data.get("stage_specs", {})
    if required_stages:
        missing = [st for st in required_stages if st not in specs]
        if missing:
            sys.exit(f"--strict-complete: {label} missing required stages: {missing}")
    expected_rounds = {}
    for st, sp in specs.items():
        if sp.get("completed_cands") != sp.get("expected_cands"):
            sys.exit(f"--strict-complete: {label} stage {st} completed {sp.get('completed_cands')} != expected {sp.get('expected_cands')}")
        expected_rounds[st] = int(sp["rounds"])
    return expected_rounds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--search-1t-root", type=Path, required=True)
    ap.add_argument("--search-mt-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--strict-complete", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    generated: list[tuple[str, str, int]] = []
    param_rows: list[dict] = []

    # ---- Single-core heatmaps (v5..v9) ---------------------------------------------------
    for ver in ("v5", "v6", "v7", "v8", "v9"):
        vdir = a.search_1t_root / ver
        if not (vdir / "objectives.csv").exists():
            subs = sorted(vdir.glob("*/objectives.csv"))
            if subs:
                vdir = subs[-1].parent
        obj_file = vdir / "objectives.csv"
        if not obj_file.exists():
            sys.exit(f"missing 1T objectives.csv for {ver} under {a.search_1t_root}")

        exp_rounds = None
        if a.strict_complete:
            req_st = ["D"]
            if ver in ("v7", "v8"):
                req_st += ["A", "B_final", "C_pf"]
            else:
                req_st += ["B_grid"] + (["C_pf"] if ver != "v5" else [])
            exp_rounds = check_checkpoint_strict(vdir, f"1T {ver}", req_st)

        agg = aggregate_stage(read_objectives(obj_file), expected_rounds=exp_rounds, strict=a.strict_complete)
        all_rows = list(agg.values())
        d_rows = [v for v in all_rows if v["stage"] == "D"]
        if not d_rows:
            sys.exit(f"missing Stage D rows for {ver}")
        strict_d = max(d_rows, key=lambda r: r["median_gflops"])

        if ver in ("v7", "v8"):
            a_agg = {k: v for k, v in agg.items() if k[0] == "A"}
            emit_h1_shape_1t(ver, a_agg, a.out, generated, a.strict_complete)
            bgrid_stages = sorted({v["stage"] for v in all_rows if v["stage"].startswith("B_grid_")})
            if a.strict_complete and len(bgrid_stages) != 2:
                sys.exit(f"--strict-complete: {ver} has {len(bgrid_stages)} kept shapes, expected 2")
            for bg_st in bgrid_stages:
                sh_tag = bg_st[len("B_grid_"):]
                bg = [v for v in all_rows if v["stage"] == bg_st]
                bs = [v for v in all_rows if v["stage"] == f"B_slice_{sh_tag}"]
                emit_h2_3d_slices(ver, sh_tag, bg, bs, a.out, generated, a.strict_complete)
        else:
            bg = [v for v in all_rows if v["stage"] == "B_grid"]
            bs = [v for v in all_rows if v["stage"].startswith("B_slice")]
            sh = (bg[0]["mr"], bg[0]["nr"]) if bg else (strict_d["mr"], strict_d["nr"])
            emit_h2_3d_slices(ver, f"{sh[0]}x{sh[1]}", bg, bs, a.out, generated, a.strict_complete)

        if ver in ("v6", "v7", "v8", "v9"):
            pf_rows = [v for v in all_rows if v["stage"] == "C_pf"]
            emit_h3_prefetch(ver, pf_rows, a.out, generated, a.strict_complete)

        win_sh_tag = f"{strict_d['mr']}x{strict_d['nr']}"
        slice_match = [v for v in all_rows if v["stage"] == f"B_slice_{win_sh_tag}"]
        if not slice_match:
            if a.strict_complete:
                sys.exit(f"--strict-complete: missing B_slice_{win_sh_tag} for {ver} winner")
            slice_match = d_rows
        ps = plateau_summary(slice_match, strict_d, f"B_slice_{win_sh_tag}")
        param_rows.append({"version": ver, "topology": "1T", "threads": 1, **ps})

    # ---- Multi-core heatmaps (v10..v13) --------------------------------------------------
    mt_obj = a.search_mt_dir / "objectives.csv"
    if not mt_obj.exists():
        sys.exit(f"missing multi-core objectives.csv at {mt_obj}")
    mt_exp_rounds = None
    if a.strict_complete:
        req_mt = [f"MA_{v}_{tp}" for v in ("v10", "v12") for tp in ("8T_8p0", "16T_8p8")]
        req_mt += [f"MB_{v}_{tp}" for v, tp in [
            ("v10", "8T_8p0"), ("v10", "16T_8p8"), ("v11", "8T_8p0"), ("v11", "16T_8p8"),
            ("v12", "8T_8p0"), ("v12", "8T_4p4"), ("v12", "16T_8p8"),
            ("v13", "8T_8p0"), ("v13", "8T_4p4"), ("v13", "16T_8p8"),
        ]]
        req_mt += [st.replace("MB_", "MD_") for st in req_mt if st.startswith("MB_")]
        mt_exp_rounds = check_checkpoint_strict(a.search_mt_dir, "MT search", req_mt)

    mt_agg = list(aggregate_stage(read_objectives(mt_obj), expected_rounds=mt_exp_rounds,
                                  strict=a.strict_complete).values())

    ma_stages = sorted({v["stage"] for v in mt_agg if v["stage"].startswith("MA_")})
    for st in ma_stages:
        sub = [v for v in mt_agg if v["stage"] == st]
        shapes = sorted({(v["mr"], v["nr"]) for v in sub}, key=lambda s: (s[1], s[0]))
        kcs = sorted({v["kc"] for v in sub})
        if a.strict_complete and (len(shapes) != 4 or len(kcs) != 3):
            sys.exit(f"--strict-complete: {st} has {len(shapes)}x{len(kcs)}, expected 4x3")
        mat, ann = [], []
        best_rc, best_g = None, -1.0
        for i, (mr, nr) in enumerate(shapes):
            rm, ra = [], []
            for j, kc in enumerate(kcs):
                hits = [v for v in sub if (v["mr"], v["nr"], v["kc"]) == (mr, nr, kc)]
                if not hits:
                    rm.append(math.nan); ra.append("NA")
                else:
                    win_cell = max(hits, key=lambda x: x["median_gflops"])
                    g = win_cell["median_gflops"]
                    rm.append(g); ra.append(f"{g:.1f}\nMc={win_cell['mc']}")
                    if g > best_g:
                        best_g = g; best_rc = (i, j)
            mat.append(rm); ann.append(ra)
        stem = a.out / f"h1_mt_{st.lower()}"
        na_ma = save_heatmap(
            mat, ann, [f"{m}x{n}" for m, n in shapes], [str(k) for k in kcs],
            f"Multi-Core {st}: Shape x KC Screening",
            "KC", "Microkernel Shape", "Best Median GFLOPS",
            stem, cmap="cividis", best_coord=best_rc,
        )
        generated.append(("H1", stem.name, na_ma))

    mb_rows = [v for v in mt_agg if v["stage"].startswith("MB_")]
    tier_limits = {}
    for tier in (8, 16):
        vals = [v["median_gflops"] for v in mb_rows if v["threads"] == tier]
        if vals:
            tier_limits[tier] = (min(vals), max(vals))

    mt_scenarios = sorted({(v["stage"], v["version"], v["topology"], v["threads"]) for v in mb_rows})
    for st, ver, topo, thr in mt_scenarios:
        sub = [v for v in mb_rows if v["stage"] == st]
        mcs = sorted({v["mc"] for v in sub})
        ncs = sorted({v["nc"] for v in sub})
        if a.strict_complete and (len(mcs) != 7 or len(ncs) != 6):
            sys.exit(f"--strict-complete: {st} has {len(mcs)}x{len(ncs)}, expected 7x6")
        mn_map = {(v["mc"], v["nc"]): v for v in sub}
        peak = max(v["median_gflops"] for v in sub)
        vmin, vmax = tier_limits.get(thr, (None, None))
        mat, ann, hi_mask = [], [], []
        best_rc = None
        for i, mc in enumerate(mcs):
            rm, ra, rh = [], [], []
            tasks_1024 = math.ceil(1024 / mc)
            for j, nc in enumerate(ncs):
                v = mn_map.get((mc, nc))
                if v is None:
                    rm.append(math.nan); ra.append("NA"); rh.append(False)
                else:
                    g = v["median_gflops"]
                    rm.append(g); ra.append(f"{g:.1f}\n({tasks_1024} rows)")
                    rh.append(g >= 0.99 * peak)
                    if abs(g - peak) < 1e-9:
                        best_rc = (i, j)
            mat.append(rm); ann.append(ra); hi_mask.append(rh)
        stem = a.out / f"h4_mt_{ver}_{topo}_mc_nc"
        na_h4 = save_heatmap(
            mat, ann, [f"MC={m}" for m in mcs], [f"NC={n}" for n in ncs],
            f"{ver.upper()} ({S.VERSIONS[ver][0]}) @ {topo}: Thread-Aware MC x NC (KC={sub[0]['kc']})",
            "NC", "MC", "Median GeoMean GFLOPS",
            stem, cmap="viridis", vmin=vmin, vmax=vmax,
            highlight_mask=hi_mask, best_coord=best_rc,
        )
        generated.append(("H4", stem.name, na_h4))

        md_rows = [v for v in mt_agg if v["stage"] == f"MD_{ver}_{topo}"]
        if not md_rows:
            if a.strict_complete:
                sys.exit(f"--strict-complete: missing MD_{ver}_{topo}")
            md_rows = sub
        strict_md = max(md_rows, key=lambda x: x["median_gflops"])
        ps = plateau_summary(sub, strict_md, st)
        param_rows.append({"version": ver, "topology": topo, "threads": thr, **ps})

    idx_lines = [
        "# Generated Heatmaps Index",
        "",
        f"Total heatmaps generated: **{len(generated)}** (`.png` + `.svg` pairs)",
        "",
        "| Category | Filename Stem | PNG | SVG | NA Cells |",
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for cat, stem, na in generated:
        idx_lines.append(f"| {cat} | `{stem}` | `{stem}.png` | `{stem}.svg` | {na} NA |")
    (a.out / "HEATMAP_INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    md_lines = [
        "# Final Tuned Parameters & Working-Set Summary",
        "",
        "Note: `Strict Winner` is selected from the 8-round finalist stage (D / M-D). "
        "`1% Plateau` is computed strictly within the single coherent grid batch (`B_slice` for 1T, `MB` for MT).",
        "",
        "| Version | Topology | Strict Winner (`params`) | Strict GFLOPS | Same-Batch Grid Peak (`batch`) | Batch Peak GFLOPS | 1% Batch Plateau Rep | 1% MC Range | 1% NC Range | $A_r+B_r$ L1d Ways | $A_c$ (4K Pages) | $B_c$ (KiB) |",
        "| :--- | :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: |",
    ]
    csv_out = a.out / "FINAL_TUNED_PARAMETERS.csv"
    with csv_out.open("w", newline="", encoding="utf-8") as cf:
        w = csv.writer(cf)
        w.writerow(["version", "topology", "threads", "strict_params", "strict_gflops",
                    "batch_name", "batch_peak_params", "batch_peak_gflops",
                    "plateau_rep_params", "plateau_rep_gflops", "mc_range_1pct", "nc_range_1pct",
                    "kc_range_1pct", "ar_br_ways", "ac_kib", "ac_4k_pages", "bc_kib"])
        for r in param_rows:
            s = r["strict"]
            gb = r["grid_best"]
            rep = r["rep"]
            md_lines.append(
                f"| `{r['version']}` | `{r['topology']}` | `{s['params']}` | {s['median_gflops']:.2f} | "
                f"`{gb['params']}` (`{r['batch_label']}`) | {gb['median_gflops']:.2f} | `{rep['params']}` | "
                f"{r['mc_range']} | {r['nc_range']} | {r['ar_br_ways']:.2f} / 8 | "
                f"{r['ac_kib']:.1f} KiB ({r['ac_pages']} p) | {r['bc_kib']:.1f} |"
            )
            w.writerow([
                r["version"], r["topology"], r["threads"], s["params"], f"{s['median_gflops']:.4f}",
                r["batch_label"], gb["params"], f"{gb['median_gflops']:.4f}",
                rep["params"], f"{rep['median_gflops']:.4f}", r["mc_range"], r["nc_range"], r["kc_range"],
                f"{r['ar_br_ways']:.2f}", f"{r['ac_kib']:.1f}", r["ac_pages"], f"{r['bc_kib']:.1f}",
            ])
    (a.out / "FINAL_TUNED_PARAMETERS.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Generated {len(generated)} heatmap pairs (.png+.svg) and parameter tables in {a.out}")
    if a.strict_complete:
        if len(generated) != 43:
            sys.exit(f"--strict-complete: expected 43 heatmaps, generated {len(generated)}")
        incomplete = [(c, s, na) for c, s, na in generated if na > 0]
        if incomplete:
            sys.exit(f"--strict-complete: unexpected NA cells in heatmaps: {incomplete}")


if __name__ == "__main__":
    main()
