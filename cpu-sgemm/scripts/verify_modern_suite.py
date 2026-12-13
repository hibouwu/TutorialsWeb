#!/usr/bin/env python3
"""Unified step-level and suite-level completeness & quality validator for `run_modern_suite.sh`.

Used identically by:
  1. `step_done` during `RESUME_DIR` resume (`--step <step_name>`): refuses to skip a step
     if ANY of its expected CSVs, CIs, heatmaps, expected size counts, or formal A/A zero-bias
     assertions is missing or violated.
  2. Final suite verification & `MODERN_OVERVIEW.md` generation (`--write-overview`).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

REQUIRED_SWEEP_STAGES = 21

HEATMAP_STEMS = [
    "hm01_v14_512_shape_kc", "hm02_v14_512_mc_nc",
    "hm03_v14_avx2_shape_kc", "hm04_v14_avx2_mc_nc",
    "hm05_v14_sup_crossover", "hm06_v14_lock_emp_vs_solver",
    "hm07_v15_shape_kc_8T_8p0", "hm08_v15_shape_kc_16T_8p8",
    "hm09_v15_mc_nc_8T_8p0", "hm10_v15_mc_nc_8T_4p4", "hm11_v15_mc_nc_16T_8p8",
    "hm12_v16_mc_nc_8T_8p0", "hm13_v16_mc_nc_10T_8p2", "hm14_v16_mc_nc_16T_8p8",
    "hm15_v16_avx2_shape_kc_16T_8p8", "hm16_v16_avx2_mc_nc_16T_8p8",
    "hm17_mt_sup_gate_16T_8p8", "hm18_v17_splitk_factor",
    "hm19_v17_col_sup_kc", "hm20_v18_nt_nc_crossover",
    "hm21_mt_lock_emp_vs_solver",
]


def step_contract(quick: bool) -> dict[str, dict]:
    n_aa = 2 if quick else 3
    n_1t_hold = 2 if quick else 7
    n_mt_hold = 2 if quick else 8
    n_14_sup = 2 if quick else 5
    n_14_sk = 2 if quick else 4
    n_14_epi = 2 if quick else 4
    n_16_asym = 2 if quick else 5
    n_17_sk = 3 if quick else 7
    n_17_sq = 2 if quick else 4
    n_17_epi = 2 if quick else 4
    n_18_pre = 3 if quick else 6
    n_18_lg = 2 if quick else 4

    hm_files = ["heatmaps/MODERN_SEARCH_PARAMETERS.md", "heatmaps/HEATMAP_INDEX.md"]
    for s in HEATMAP_STEMS:
        hm_files.append(f"heatmaps/{s}.png")
        hm_files.append(f"heatmaps/{s}.svg")

    return {
        "phase0_verify": {
            "phase": 0,
            "files": ["phase0_verify.log"],
            "summaries": [],
            "cis": [],
        },
        "phase0_aa_1T": {
            "phase": 0,
            "files": [],
            "summaries": [],
            "cis": [("phase0_aa/1T/ci.csv", n_aa, True)],
        },
        "phase0_aa_8T_4p4": {
            "phase": 0,
            "files": [],
            "summaries": [],
            "cis": [("phase0_aa/8T_4p4/ci.csv", n_aa, True)],
        },
        "phase0_aa_16T_8p8": {
            "phase": 0,
            "files": [],
            "summaries": [],
            "cis": [("phase0_aa/16T_8p8/ci.csv", n_aa, True)],
        },
        "phase1_reverify_static": {
            "phase": 1,
            "files": ["phase1_reverify_static/reverify_summary.md"],
            "summaries": [],
            "cis": [
                ("phase1_reverify_static/rev_1t_avx2_openblas_vs_v7/ci.csv", n_1t_hold, False),
                ("phase1_reverify_static/rev_1t_v8_vs_v9/ci.csv", n_1t_hold, False),
                ("phase1_reverify_static/rev_1t_openblas512_vs_v8/ci.csv", n_1t_hold, False),
                ("phase1_reverify_static/rev_16t_v10_vs_v11/ci.csv", n_mt_hold, False),
                ("phase1_reverify_static/rev_16t_v11_vs_v12/ci.csv", n_mt_hold, False),
                ("phase1_reverify_static/rev_16t_v12_vs_v13/ci.csv", n_mt_hold, False),
                ("phase1_reverify_static/rev_4p4_v12_vs_v13/ci.csv", n_mt_hold, False),
                ("phase1_reverify_static/rev_16t_openblas512_vs_v13/ci.csv", n_mt_hold, False),
                ("phase1_reverify_static/rev_16t_openblas_zen_vs_v13/ci.csv", n_mt_hold, False),
            ],
        },
        "phase1_s1_acc_scheduler": {
            "phase": 1,
            "files": [],
            "summaries": [("phase1_s1_acc_scheduler/s1_summary.csv", ["median_gflops", "spread_pct"])],
            "cis": [],
        },
        "phase1_s2_hugepage_ws": {
            "phase": 1,
            "files": [],
            "summaries": [(
                "phase1_s2_hugepage_ws/s2_summary.csv",
                ["median_gflops", "paired_gain_vs_4k_pct", "paired_ci_lo_pct", "paired_ci_hi_pct"],
            )],
            "cis": [],
        },
        "phase1_s3_simd_pack": {
            "phase": 1,
            "files": [],
            "summaries": [(
                "phase1_s3_simd_pack/s3_summary.csv",
                ["scalar_gflops", "simd_gflops", "simd_gain_pct", "simd_pad64_gflops", "pad64_inc_gain_pct"],
            )],
            "cis": [],
        },
        "phase2_modern_sweep": {
            "phase": 2,
            "files": ["search_modern/checkpoint.json", "search_modern/modern_locked.json"],
            "summaries": [("search_modern/modern_objectives.csv", ["objective_gflops"])],
            "cis": [],
            "check_sweep_ckpt": True,
        },
        "phase3_exp14_jit_1t": {
            "phase": 3,
            "files": ["phase3_exp14_jit_1t/cold_init.json"],
            "summaries": [],
            "cis": [
                ("phase3_exp14_jit_1t/sup_v8_vs_v14/ci.csv", n_14_sup, False),
                ("phase3_exp14_jit_1t/sup_v9_vs_v14/ci.csv", n_14_sup, False),
                ("phase3_exp14_jit_1t/sup_openblas_vs_v14/ci.csv", n_14_sup, False),
                ("phase3_exp14_jit_1t/sup_avx2_v7_vs_v14/ci.csv", n_14_sup, False),
                ("phase3_exp14_jit_1t/sup_avx2_openblas_vs_v14/ci.csv", n_14_sup, False),
                ("phase3_exp14_jit_1t/hold_v8_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/hold_v9_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/hold_openblas_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/hold_auto_openblas_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/hold_avx2_v7_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/hold_avx2_openblas_vs_v14/ci.csv", n_1t_hold, False),
                ("phase3_exp14_jit_1t/skinny_openblas_vs_v14/ci.csv", n_14_sk, False),
                ("phase3_exp14_jit_1t/skinny_avx2_openblas_vs_v14/ci.csv", n_14_sk, False),
                ("phase3_exp14_jit_1t/epilogue_bias_relu/ci.csv", n_14_epi, False),
                ("phase3_exp14_jit_1t/epilogue_beta_bias_relu/ci.csv", n_14_epi, False),
                ("phase3_exp14_jit_1t/epilogue_avx2_bias_relu/ci.csv", n_14_epi, False),
            ],
        },
        "phase3_exp15_jit_ccd": {
            "phase": 3,
            "files": [],
            "summaries": [("phase3_exp15_jit_ccd/probes/summary.csv", ["gflops"])],
            "cis": [
                ("phase3_exp15_jit_ccd/small_16t_v13_vs_v15/ci.csv", 2, False),
                ("phase3_exp15_jit_ccd/mt_8p0_v13_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_4p4_v13_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_16t_v13_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_16t_v12_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_16t_openblas_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_16t_openblas_zen_vs_v15/ci.csv", n_mt_hold, False),
                ("phase3_exp15_jit_ccd/mt_16t_avx2_zen_vs_v15/ci.csv", n_mt_hold, False),
            ],
        },
        "phase3_exp16_worksteal": {
            "phase": 3,
            "files": ["phase3_exp16_worksteal/exp16_tail_summary.md"],
            "summaries": [(
                "phase3_exp16_worksteal/exp16_tail_summary.csv",
                ["base_p99_ms", "new_p99_ms", "p99_reduction_x"],
            )],
            "cis": [
                ("phase3_exp16_worksteal/homo_8p0_v15_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/homo_4p4_v15_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/homo_16t_v15_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/homo_16t_openblas_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/homo_16t_openblas_zen_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/homo_16t_avx2_zen_vs_v16/ci.csv", n_mt_hold, False),
                ("phase3_exp16_worksteal/asym_8p2_v15_vs_v16/ci.csv", n_16_asym, False),
                ("phase3_exp16_worksteal/asym_8p2_openblas_vs_v16/ci.csv", n_16_asym, False),
                ("phase3_exp16_worksteal/asym_8p2_openblas_zen_vs_v16/ci.csv", n_16_asym, False),
                ("phase3_exp16_worksteal/disturbed_16t_v15_vs_v16/ci.csv", n_16_asym, False),
                ("phase3_exp16_worksteal/disturbed_16t_openblas_zen_vs_v16/ci.csv", n_16_asym, False),
            ],
        },
        "phase3_exp17_brgemm_splitk": {
            "phase": 3,
            "files": ["phase3_exp17_brgemm_splitk/exp17_summary.md"],
            "summaries": [],
            "cis": [
                ("phase3_exp17_brgemm_splitk/skinny_v16_vs_v17/ci.csv", n_17_sk, False),
                ("phase3_exp17_brgemm_splitk/skinny_openblas_vs_v17/ci.csv", n_17_sk, False),
                ("phase3_exp17_brgemm_splitk/skinny_openblas_zen_vs_v17/ci.csv", n_17_sk, False),
                ("phase3_exp17_brgemm_splitk/skinny_avx2_zen_vs_v17/ci.csv", n_17_sk, False),
                ("phase3_exp17_brgemm_splitk/square_v16_vs_v17/ci.csv", n_17_sq, False),
                ("phase3_exp17_brgemm_splitk/epi16t_bias_relu_512/ci.csv", n_17_epi, False),
                ("phase3_exp17_brgemm_splitk/epi16t_bias_relu_zen/ci.csv", n_17_epi, False),
            ],
        },
        "phase3_exp18_prepack_nt": {
            "phase": 3,
            "files": ["phase3_exp18_prepack_nt/exp18_summary.md"],
            "summaries": [],
            "cis": [
                ("phase3_exp18_prepack_nt/prepack_online_vs_prepacked/ci.csv", n_18_pre, False),
                ("phase3_exp18_prepack_nt/prepack_v17_vs_v18/ci.csv", n_18_pre, False),
                ("phase3_exp18_prepack_nt/prepack_openblas_vs_v18/ci.csv", n_18_pre, False),
                ("phase3_exp18_prepack_nt/prepack_openblas_zen_vs_v18/ci.csv", n_18_pre, False),
                ("phase3_exp18_prepack_nt/large_v17_vs_v18_snake/ci.csv", n_18_lg, False),
                ("phase3_exp18_prepack_nt/large_v18_snake_vs_nt/ci.csv", n_18_lg, False),
                ("phase3_exp18_prepack_nt/large_v18_beta1_gate_ctrl/ci.csv", n_18_lg, False),
                ("phase3_exp18_prepack_nt/large_openblas_vs_v18/ci.csv", n_18_lg, False),
                ("phase3_exp18_prepack_nt/large_openblas_zen_vs_v18/ci.csv", n_18_lg, False),
                ("phase3_exp18_prepack_nt/large_avx2_zen_vs_v18/ci.csv", n_18_lg, False),
            ],
        },
        "phase4_modern_curves": {
            "phase": 4,
            "files": [
                "phase4_modern_curves/curve_modern_1t.md",
                "phase4_modern_curves/curve_modern_1t.svg",
                "phase4_modern_curves/curve_modern_mt.md",
                "phase4_modern_curves/curve_modern_scaling.md",
                "phase4_modern_curves/curve_modern_16t.svg",
                "phase4_modern_curves/curve_modern_mt_all.svg",
            ],
            "summaries": [
                ("phase4_modern_curves/summary_1t.csv", ["gflops"]),
                ("phase4_modern_curves/summary_mt.csv", ["gflops"]),
            ],
            "cis": [],
        },
        "phase4_modern_pmu": {
            "phase": 4,
            "files": ["phase4_modern_pmu/pmu_comparison.md"],
            "summaries": [("phase4_modern_pmu/pmu_comparison.csv", ["N"])],
            "cis": [],
        },
        "phase4_modern_heatmaps": {
            "phase": 4,
            "files": hm_files,
            "summaries": [("heatmaps/MODERN_SEARCH_PARAMETERS.csv", ["grid_peak_gflops"])],
            "cis": [],
        },
    }


def validate_one_step(
    suite: Path, spec: dict, is_informal: bool, min_procs: int,
) -> tuple[list[str], list[tuple[str, dict]]]:
    errors = []
    ci_rows_collected = []

    for rel in spec["files"]:
        p = suite / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty expected output: {rel}")

    if spec.get("check_sweep_ckpt"):
        cp = suite / "search_modern" / "checkpoint.json"
        if cp.is_file():
            try:
                ck = json.loads(cp.read_text(encoding="utf-8"))
                done_st = ck.get("completed_stages", [])
                if len(done_st) < REQUIRED_SWEEP_STAGES:
                    errors.append(
                        f"search_modern/checkpoint.json has {len(done_st)}/{REQUIRED_SWEEP_STAGES} stages"
                    )
            except Exception as exc:
                errors.append(f"search_modern/checkpoint.json parse error: {exc}")

    for rel, num_cols in spec["summaries"]:
        p = suite / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty summary CSV: {rel}")
            continue
        rows = list(csv.DictReader(p.open("r", newline="", encoding="utf-8")))
        if not rows:
            errors.append(f"{rel}: 0 data rows")
            continue
        for idx, r in enumerate(rows, 1):
            for col in num_cols:
                try:
                    v = float(r[col])
                    if not math.isfinite(v):
                        errors.append(f"{rel}:row{idx} non-finite {col}={r[col]!r}")
                except Exception:
                    errors.append(f"{rel}:row{idx} invalid {col}={r.get(col)!r}")

    for rel, min_rows, is_aa in spec["cis"]:
        p = suite / rel
        if not p.is_file() or p.stat().st_size == 0:
            errors.append(f"missing or empty CI CSV: {rel}")
            continue
        rows = list(csv.DictReader(p.open("r", newline="", encoding="utf-8")))
        if len(rows) < min_rows:
            errors.append(f"{rel}: has {len(rows)} size rows, expected >= {min_rows}")
            continue
        seen_n = set()
        for r in rows:
            n_val = r.get("N", "")
            if n_val in seen_n:
                errors.append(f"{rel}: duplicate N={n_val} in CI table (split config groups?)")
            seen_n.add(n_val)
            procs = int(r.get("processes") or 0)
            dropped = int(r.get("dropped") or 0)
            verdict = r.get("verdict", "")
            if verdict == "no_interval" or procs < min_procs:
                errors.append(
                    f"{rel}:N={n_val} incomplete interval (processes={procs}, min={min_procs}, verdict={verdict!r})"
                )
            if not is_informal and dropped > 0:
                errors.append(f"{rel}:N={n_val} dropped={dropped} blocks in formal run")
            if is_aa and not is_informal and verdict in ("superior", "inferior"):
                errors.append(f"{rel}:N={n_val} formal A/A zero-bias check failed (verdict={verdict})")
            try:
                sp = float(r["speedup"])
                g = float(r["gain"])
                lo = float(r["gain_lo"])
                hi = float(r["gain_hi"])
                if not all(math.isfinite(x) for x in (sp, g, lo, hi)) or sp <= 0.0:
                    raise ValueError("non-finite")
            except Exception:
                errors.append(f"{rel}:N={n_val} invalid speedup/gain fields")
                continue
            ci_rows_collected.append((rel, r))

    return errors, ci_rows_collected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("suite_dir", type=Path)
    ap.add_argument("--quick", default="0")
    ap.add_argument("--r0", default="")
    ap.add_argument("--step", default="", help="Validate a single named step (for RESUME_DIR)")
    ap.add_argument("--skip-phases", default="", help="Comma-separated skipped phase numbers (0..4)")
    ap.add_argument("--write-overview", action="store_true")
    a = ap.parse_args()

    suite = a.suite_dir
    is_quick = (a.quick == "1") or suite.name.endswith("-QUICK")
    is_informal = is_quick or suite.name.endswith("-FORCED")
    if a.r0:
        min_procs = int(a.r0)
    else:
        min_procs = 2 if is_quick else 12
    if not is_informal and min_procs < 12:
        min_procs = 12

    contracts = step_contract(is_quick)

    if a.step:
        if a.step not in contracts:
            sys.exit(f"unknown step {a.step!r}")
        errs, _ = validate_one_step(suite, contracts[a.step], is_informal, min_procs)
        if errs:
            sys.exit("\n".join(errs))
        return

    skipped = {int(x) for x in a.skip_phases.split(",") if x.strip() != ""}
    done_file = suite / "COMPLETED_STEPS.txt"
    fail_file = suite / "FAILED_STEPS.txt"
    done_steps = [x for x in done_file.read_text(encoding="utf-8").splitlines() if x.strip()] if done_file.exists() else []
    fail_steps = [x for x in fail_file.read_text(encoding="utf-8").splitlines() if x.strip()] if fail_file.exists() else []

    all_errors = []
    if fail_steps:
        all_errors.append(f"FAILED_STEPS.txt is non-empty: {fail_steps}")

    all_ci_rows = []
    expected_ci_count = 0
    for sname, spec in contracts.items():
        ph = spec["phase"]
        if ph in skipped:
            continue
        if sname == "phase4_modern_heatmaps" and 2 in skipped:
            continue
        expected_ci_count += len(spec["cis"])
        errs, c_rows = validate_one_step(suite, spec, is_informal, min_procs)
        all_errors.extend(f"[{sname}] {e}" for e in errs)
        all_ci_rows.extend(c_rows)

    if a.write_overview:
        skip_note = f"`{sorted(skipped)}`" if skipped else "`none (full 5-phase run)`"
        mode_note = "`INFORMAL (QUICK/FORCED)`" if is_informal else "`FORMAL LOCKED`"
        lines = [
            f"# 现代自适应与运行时 JIT SGEMM 六小时实验总览（`{suite.name}`）\n",
            f"- 输出目录：`{suite}`",
            f"- 运行等级：{mode_note}（最低进程数门禁 `min_procs={min_procs}`）",
            f"- 跳过阶段：{skip_note}",
            f"- 已完成步骤（{len(done_steps)}）：`{', '.join(done_steps)}`",
            f"- 失败/告警步骤（{len(fail_steps)}）：`{', '.join(fail_steps) if fail_steps else 'none'}`\n",
            f"## 全套 Tier 2 配对置信区间总表（{expected_ci_count} 组 `ci.csv`）\n",
            "| 阶段目录 | 对比项 | `base -> new` | 形状/尺寸 `N` | 线程 | 进程数 | 丢弃块 | 频率超差块 | 加速比 `S` | 置信等级 | 增益 `g` [CI] | 判定 |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |",
        ]
        for rel, r in all_ci_rows:
            ci_p = Path(rel)
            batch = ci_p.parent.parent.name
            comp = ci_p.parent.name
            procs = int(r.get("processes") or 0)
            dropped = int(r.get("dropped") or 0)
            f_chk = int(r.get("freq_blocks_checked") or 0)
            f_ovr = int(r.get("freq_blocks_over") or 0)
            sp = float(r["speedup"])
            g = float(r["gain"]) * 100.0
            lo = float(r["gain_lo"]) * 100.0
            hi = float(r["gain_hi"]) * 100.0
            conf = float(r.get("confidence") or 0.95)
            m_comp = int(r.get("comparisons") or 1)
            lvl = f"{conf:.0%}" if m_comp <= 1 else f"{1.0 - (1.0 - conf) / m_comp:.3%} (M={m_comp})"
            lines.append(
                f"| `{batch}` | `{comp}` | `{r['base']} -> {r['new']}` | `{r['N']}` | {r['threads']} | "
                f"{procs} | {dropped} | `{f_ovr}/{f_chk}` | {sp:.5f} | `{lvl}` | "
                f"`{g:+.2f}% [{lo:+.2f}%, {hi:+.2f}%]` | `{r['verdict']}` |"
            )

        for sub_rel in (
            "heatmaps/MODERN_SEARCH_PARAMETERS.md",
            "heatmaps/HEATMAP_INDEX.md",
            "phase3_exp16_worksteal/exp16_tail_summary.md",
            "phase3_exp17_brgemm_splitk/exp17_summary.md",
            "phase4_modern_pmu/pmu_comparison.md",
        ):
            sp_file = suite / sub_rel
            if sp_file.is_file():
                lines.extend(["", "---", "", sp_file.read_text(encoding="utf-8").strip()])

        (suite / "MODERN_OVERVIEW.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"Wrote {suite / 'MODERN_OVERVIEW.md'}")

    if all_errors:
        sys.exit("MODERN_OVERVIEW completeness/quality check failed:\n  " + "\n  ".join(all_errors))


if __name__ == "__main__":
    main()
