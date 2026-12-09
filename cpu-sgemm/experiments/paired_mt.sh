#!/usr/bin/env bash
# Multi-core Tier 2 ABBA paired confirmation (steps 10..13 + Cooperlake/Zen MT OpenBLAS + controls):
#   step10_1t            : v8 (1T) vs v10 (1T) at identical v8-locked params (on 1T holdout sizes)
#   step11_8p0/16t       : v10 (omp_ic) vs v11 (omp_shared_b)
#   step12_8p0/16t       : v11 (omp_shared_b) vs v12 (omp_ic_jr)
#   step13_8p0/4p4/16t   : v12 (omp_ic_jr) vs v13 (omp_ccd)
#   stepref_mt_512       : v13 (omp_ccd) vs openblas (Cooperlake AVX-512) on 16T (ABBA)
#   stepref_mt_zen       : v13 (omp_ccd) vs openblas_zen_mt (OPENBLAS_CORETYPE=Zen) on 16T
#   stepctrl_v13_8p0_same: v12 vs v13 at identical 8+0 params on 8T 8+0 (pure barrier/dispatch contour)
#   stepctrl_v13_asm     : v13 vs v13_asm (12x32 asm) on 16T (pure asm microkernel contour, pfc=0)
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS GOTO_NUM_THREADS OPENBLAS_CORETYPE || true

QUICK=${QUICK:-0}
LOCKED_MT=${LOCKED_MT:-}
ALLOW_DEFAULTS=${ALLOW_DEFAULTS:-0}
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
PLAN_GAIN=${PLAN_GAIN:-}
COMPARISONS=${COMPARISONS:-}
CONTROLS=${CONTROLS:-1}

if [[ $QUICK == 1 ]]; then
    SIZES_1T=${SIZES_1T:-384,511}; SIZES=${SIZES:-384,768}
    R0=${R0:-2}; MAX_SESSIONS=${MAX_SESSIONS:-4}; BLOCKS=${BLOCKS:-1}
    DIAG=${DIAG:-0}; DIAG_REPS=${DIAG_REPS:-5}; ZEN_PAIRS=${ZEN_PAIRS:-2}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 1 --reps 3}
else
    SIZES_1T=${SIZES_1T:-384,511,513,768,1023,1025,1536}
    SIZES=${SIZES:-384,768,1023,1025,1536,2560,3840}
    BLOCKS=${BLOCKS:-2}; DIAG=${DIAG:-1}; DIAG_REPS=${DIAG_REPS:-40}; ZEN_PAIRS=${ZEN_PAIRS:-12}
    if [[ $CONFIDENCE == 0.99 ]]; then R0=${R0:-16}; else R0=${R0:-12}; fi
    MAX_SESSIONS=${MAX_SESSIONS:-40}
    BENCH_EXTRA=${BENCH_EXTRA:---warmup 2 --reps 10}
fi
BATCH=${BATCH:-auto}

EXP_VARS=(LOCKED_MT SIZES_1T SIZES CONFIDENCE R0 MAX_SESSIONS BLOCKS BATCH THRESHOLD PLAN_GAIN
          COMPARISONS DIAG DIAG_REPS CONTROLS ZEN_PAIRS BENCH_EXTRA QUICK ALLOW_DEFAULTS)

if [[ -z $LOCKED_MT ]]; then
    LOCKED_MT=$(ls -t "results/$HOST"/search_mt/*/locked_mt.json 2>/dev/null | head -1 || true)
fi

if [[ -z $LOCKED_MT || ! -f $LOCKED_MT ]]; then
    if [[ $ALLOW_DEFAULTS == 1 ]]; then
        echo "paired_mt: locked_mt.json not found; using source/header defaults (ALLOW_DEFAULTS=1)" >&2
        EXP_INFORMAL=1
        LOCKED_MT=""
    else
        echo "paired_mt: locked_mt.json not found (set LOCKED_MT=... or ALLOW_DEFAULTS=1)" >&2
        exit 1
    fi
fi

exp_begin paired_mt paired_mt "$@"
if [[ -z $LOCKED_MT ]]; then
    exp_require_locked v8 v10 v11 v12 v13 || true
else
    exp_require_locked v8
fi
exp_build

mt_flags_for_topo() {
    local topo=$1 versions=$2 mode=${3:-flags}
    python3 - "$LOCKED_MT" "$topo" "$versions" "$mode" "$ALLOW_DEFAULTS" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import search as S

lock_path, topo, ver_csv, mode, allow_def = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == "1"
data = json.loads(Path(lock_path).read_text(encoding="utf-8"))["locked"] if lock_path else {}
vers = [v for v in ver_csv.split(",") if v]
flags = []
want = {}
for v in vers:
    impl, src, _, _, _ = S.VERSIONS[v]
    if v in data and topo in data[v]:
        c = data[v][topo]["cand"]
    elif allow_def:
        if v in data and data[v]:
            fallback_tp = "8T_8p0" if "8T_8p0" in data[v] else next(iter(data[v]))
            c = data[v][fallback_tp]["cand"]
        else:
            c = S.source_defaults(v, src)
            c.update(S.locked_values(v) or {})
    else:
        sys.exit(f"paired_mt: missing exact locked_mt entry for ({v}, {topo})")
    mv = v.upper()
    flags.extend(f"-DSGEMM_{mv}_{S.MACRO[k]}={c[k]}" for k in sorted(c))
    want[impl] = S.params_str(v, c)
if mode == "flags":
    print(" ".join(flags))
else:
    for impl, p in want.items():
        print(f"{impl}\t{p}")
EOF
}

verify_params() {
    local dir=$1 impl=$2 want=$3
    local chk="$dir/params-$impl.csv"
    rm -f "$chk"
    taskset -c 2 "$dir/bench" --impl "$impl" --sizes 64 --reps 1 --warmup 0 --pmu off --csv "$chk" >/dev/null
    python3 - "$chk" "$impl" "$want" <<'EOF'
import csv, sys
path, impl, want = sys.argv[1:]
rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
got = [r["params"] for r in rows]
if got != [want]:
    sys.exit(f"control params mismatch for {impl}: got {got}, expected {[want]}")
EOF
}

build_custom_dir() {
    local dir=$1 flags=$2 cmake_extra=${3:-}
    log "building $dir: $flags $cmake_extra"
    if ! { cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags" \
                 -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= $cmake_extra &&
           cmake --build "$dir" -j --target bench verify; } >> "$OUT/build-mt.log" 2>&1; then
        log "build failed for $dir (see $OUT/build-mt.log)"
        exit 1
    fi
    echo "paired_mt build $dir ($flags $cmake_extra): bench sha256 $(sha256sum "$dir/bench" | cut -d' ' -f1)" \
        >> "$OUT/provenance.txt"
}

build_topo_pair_bin() {
    local dir=$1 topo=$2 vers=$3 cpus=$4 T=$5
    local flags params_list
    flags=$(mt_flags_for_topo "$topo" "$vers" flags) || exit 1
    params_list=$(mt_flags_for_topo "$topo" "$vers" params) || exit 1
    build_custom_dir "$dir" "$flags" "-DSGEMM_ENABLE_V13_ASM_CTRL=OFF"
    local impls=()
    while IFS=$'\t' read -r impl expected; do
        verify_params "$dir" "$impl" "$expected"
        impls+=("$impl")
    done <<< "$params_list"
    local impl_csv
    impl_csv=$(IFS=,; echo "${impls[*]}")
    taskset -c "$cpus" "$dir/verify" --impl "$impl_csv,openblas" --threads "$T" >> "$OUT/verify.log"
}

bin_s10="build/paired-mt-s10-$$"
bin_8p0="build/paired-mt-8p0-$$"
bin_4p4="build/paired-mt-4p4-$$"
bin_16t="build/paired-mt-16t-$$"
EXP_TMP+=("$bin_s10" "$bin_8p0" "$bin_4p4" "$bin_16t")

# step10_1t binary (v8 & v10 identical v8-locked params)
v8_flags=$(python3 scripts/tuned_flags.py v8)
v10_as_v8_flags=$(python3 scripts/tuned_flags.py v8 --as v10)
v8_want=$(python3 scripts/tuned_flags.py v8 --params)
v10_want=$(python3 scripts/tuned_flags.py v8 --as v10 --params)
build_custom_dir "$bin_s10" "$v8_flags $v10_as_v8_flags" "-DSGEMM_ENABLE_V13_ASM_CTRL=OFF"
verify_params "$bin_s10" avx512_params_tuned "$v8_want"
verify_params "$bin_s10" omp_ic "$v10_want"
taskset -c 2 "$bin_s10/verify" --impl avx512_params_tuned,omp_ic --threads 1 >> "$OUT/verify.log"

build_topo_pair_bin "$bin_8p0" "8T_8p0" "v10,v11,v12,v13" "0-7" 8
build_topo_pair_bin "$bin_4p4" "8T_4p4" "v12,v13" "0-3,8-11" 8
build_topo_pair_bin "$bin_16t" "16T_8p8" "v10,v11,v12,v13" "0-15" 16

# 1. Step 10 (1T): v8 vs v10 on 1T holdout sizes
SIZES="$SIZES_1T" CPUS=2 THREADS=1 BENCH="$bin_s10/bench" \
    paired_compare step10_1t avx512_params_tuned omp_ic

# 2-8. Steps 11..13 across 8T(8+0), 8T(4+4), 16T(8+8)
CPUS=0-7      THREADS=8  BENCH="$bin_8p0/bench" paired_compare step11_8p0 omp_ic omp_shared_b
CPUS=0-15     THREADS=16 BENCH="$bin_16t/bench" paired_compare step11_16t omp_ic omp_shared_b
CPUS=0-7      THREADS=8  BENCH="$bin_8p0/bench" paired_compare step12_8p0 omp_shared_b omp_ic_jr
CPUS=0-15     THREADS=16 BENCH="$bin_16t/bench" paired_compare step12_16t omp_shared_b omp_ic_jr
CPUS=0-7      THREADS=8  BENCH="$bin_8p0/bench" paired_compare step13_8p0 omp_ic_jr omp_ccd
CPUS=0-3,8-11 THREADS=8  BENCH="$bin_4p4/bench" paired_compare step13_4p4 omp_ic_jr omp_ccd
CPUS=0-15     THREADS=16 BENCH="$bin_16t/bench" paired_compare step13_16t omp_ic_jr omp_ccd

# 9. Reference MT Cooperlake AVX-512 (same-process ABBA)
OPENBLAS_CORETYPE=Cooperlake CPUS=0-15 THREADS=16 BENCH="$bin_16t/bench" \
    paired_compare stepref_mt_512 omp_ccd openblas
python3 - "$OUT/stepref_mt_512" <<'EOF'
import json, sys
from pathlib import Path
for mf in sorted(Path(sys.argv[1]).glob("meta-*.json")):
    m = json.loads(mf.read_text(encoding="utf-8"))
    cfg = m.get("openblas_config", "")
    if "Cooperlake" not in cfg or m.get("openblas_parallel_mode") != 2 or m.get("threads") != 16:
        sys.exit(f"{mf}: Cooperlake 16T OpenMP verification failed: {cfg!r}")
EOF

# 10-12. Extended Controls
run_ref_mt_zen() {
    local d="$OUT/stepref_mt_zen" rev cal_meta ktable want_ccd
    mkdir -p "$d"
    rev=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
    want_ccd=$(mt_flags_for_topo "16T_8p8" "v13" params | awk -F'\t' '{print $2}')

    cal_meta="$d/cal-meta.json"
    # Calibrate K with Zen coretype active so both sides match Zen's speed regime
    # shellcheck disable=SC2086
    OPENBLAS_CORETYPE=Zen taskset -c 0-15 "$bin_16t/bench" --impl omp_ccd,openblas --design abba \
        --blocks 1 --sizes "$SIZES" --threads 16 ${BENCH_EXTRA:-} --meta "$cal_meta" > "$d/cal.txt"
    ktable=$(freeze_k "$cal_meta")
    echo "$ktable" > "$d/k-table.txt"
    log "stepref_mt_zen: shared K table $ktable; running $ZEN_PAIRS interleaved process pairs on CPU 0-15"

    for ((p = 1; p <= ZEN_PAIRS; ++p)); do
        local sz
        if (( p % 2 )); then sz=$SIZES; else sz=$rev; fi
        if (( p % 2 )); then
            # shellcheck disable=SC2086
            taskset -c 0-15 "$bin_16t/bench" --impl "omp_ccd:omp_ccd" --design rounds --blocks "$BLOCKS" \
                --batch "$ktable" --sizes "$sz" --threads 16 ${BENCH_EXTRA:-} \
                --session "ref_mt_zen-p$p-ccd" --csv "$d/summary-ccd.csv" --raw "$d/raw-ccd.csv" \
                --meta "$d/meta-ccd-$p.json" > "$d/bench-ccd-$p.txt"
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Zen taskset -c 0-15 "$bin_16t/bench" --impl "openblas:openblas_zen" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" --threads 16 \
                ${BENCH_EXTRA:-} --session "ref_mt_zen-p$p-zen" --csv "$d/summary-zen.csv" \
                --raw "$d/raw-zen.csv" --meta "$d/meta-zen-$p.json" > "$d/bench-zen-$p.txt"
        else
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Zen taskset -c 0-15 "$bin_16t/bench" --impl "openblas:openblas_zen" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" --threads 16 \
                ${BENCH_EXTRA:-} --session "ref_mt_zen-p$p-zen" --csv "$d/summary-zen.csv" \
                --raw "$d/raw-zen.csv" --meta "$d/meta-zen-$p.json" > "$d/bench-zen-$p.txt"
            # shellcheck disable=SC2086
            taskset -c 0-15 "$bin_16t/bench" --impl "omp_ccd:omp_ccd" --design rounds --blocks "$BLOCKS" \
                --batch "$ktable" --sizes "$sz" --threads 16 ${BENCH_EXTRA:-} \
                --session "ref_mt_zen-p$p-ccd" --csv "$d/summary-ccd.csv" --raw "$d/raw-ccd.csv" \
                --meta "$d/meta-ccd-$p.json" > "$d/bench-ccd-$p.txt"
        fi
    done

    python3 - "$d" "$ZEN_PAIRS" "$CONFIDENCE" "$THRESHOLD" "${COMPARISONS:-1}" "$SIZES" "$want_ccd" <<'EOF' | tee "$d/ci.txt"
import csv, json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import tier2_ci as T

d = Path(sys.argv[1])
npairs = int(sys.argv[2])
conf = float(sys.argv[3])
thr = float(sys.argv[4])
comps = int(sys.argv[5])
req_sizes = [int(x) for x in sys.argv[6].split(",")]
want_ccd = sys.argv[7]

ccd_run_id = {}
zen_run_id = {}
for p in range(1, npairs + 1):
    mc = json.load(open(d / f"meta-ccd-{p}.json", encoding="utf-8"))
    mz = json.load(open(d / f"meta-zen-{p}.json", encoding="utf-8"))
    for tag, m in (("ccd", mc), ("zen", mz)):
        if m.get("threads") != 16 or m.get("placement_start", {}).get("kind") != "pinned_1to1":
            sys.exit(f"pair {p} ({tag}): bad placement/threads in meta")
    if "Zen" not in mz.get("openblas_config", "") or mz.get("openblas_parallel_mode") != 2:
        sys.exit(f"pair {p}: OPENBLAS_CORETYPE=Zen MT verification failed: {mz.get('openblas_config')}")
    ccd_run_id[p] = mc["run_id"]
    zen_run_id[p] = mz["run_id"]

def index_rows(path, expected_ids, expected_label, expected_params):
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = int(r["session_id"].split("-p")[1].split("-")[0])
            n = int(r["N"])
            if r["run_id"] != expected_ids[p] or r["label"] != expected_label:
                sys.exit(f"{path}: run_id/label mismatch at pair {p} N={n}")
            if expected_params and r["params"] != expected_params:
                sys.exit(f"{path}: params {r['params']!r} != {expected_params!r}")
            if (p, n) in out:
                sys.exit(f"{path}: duplicate row for pair={p}, N={n}")
            out[(p, n)] = r
    return out

ccd_map = index_rows(d / "summary-ccd.csv", ccd_run_id, "omp_ccd", want_ccd)
zen_map = index_rows(d / "summary-zen.csv", zen_run_id, "openblas_zen", "-")

alpha = (1.0 - conf) / comps
out_rows = []
print("Paired interleaved independent processes: omp_ccd (base) vs openblas_zen_mt (new), 16T CPU 0-15")
for n in req_sizes:
    deltas = []
    freq_over = 0
    for p in range(1, npairs + 1):
        rc = ccd_map.get((p, n))
        rz = zen_map.get((p, n))
        if not rc or not rz:
            continue
        tc, tz = float(rc["median_s"]), float(rz["median_s"])
        if not (tc > 0 and tz > 0):
            continue
        deltas.append(math.log(tc) - math.log(tz))
        frc, frz = rc.get("freq_ratio", "nan"), rz.get("freq_ratio", "nan")
        if frc not in ("", "nan") and frz not in ("", "nan"):
            fc, fz = float(frc), float(frz)
            if fc > 0 and abs(fz / fc - 1.0) >= 0.0025:
                freq_over += 1
    m = len(deltas)
    if m < 2:
        print(f"N={n:4d} pairs={m} verdict=no_interval")
        out_rows.append({
            "base": "omp_ccd", "new": "openblas_zen_mt", "N": n, "processes": m,
            "gain": "", "gain_lo": "", "gain_hi": "",
            "verdict": "no_interval", "freq_blocks_over": freq_over,
        })
        continue
    mean_d = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    se = sd / math.sqrt(m)
    crit = T.t_ppf(1.0 - alpha / 2.0, m - 1)
    lo_d, hi_d = mean_d - crit * se, mean_d + crit * se
    gain, lo_g, hi_g = math.exp(mean_d) - 1.0, math.exp(lo_d) - 1.0, math.exp(hi_d) - 1.0
    vcode, _ = T.verdict(lo_g, hi_g, thr)
    print(f"N={n:4d} pairs={m} gain={100*gain:+.2f}% CI=[{100*lo_g:+.2f}%, {100*hi_g:+.2f}%] "
          f"verdict={vcode} freq_over={freq_over}")
    out_rows.append({
        "base": "omp_ccd", "new": "openblas_zen_mt", "N": n, "processes": m,
        "gain": f"{gain:.6f}", "gain_lo": f"{lo_g:.6f}", "gain_hi": f"{hi_g:.6f}",
        "verdict": vcode, "freq_blocks_over": freq_over,
    })

with open(d / "ci.csv", "w", newline="", encoding="utf-8") as cf:
    w = csv.DictWriter(cf, fieldnames=["base", "new", "N", "processes", "gain", "gain_lo", "gain_hi", "verdict", "freq_blocks_over"])
    w.writeheader()
    w.writerows(out_rows)
EOF
}

run_ctrl_v13_8p0_same() {
    local same_info same_flags same_want bin_same="build/paired-mt-8p0-same-$$"
    EXP_TMP+=("$bin_same")
    same_info=$(python3 - "$LOCKED_MT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import search as S

lock_path = sys.argv[1]
data = json.loads(Path(lock_path).read_text(encoding="utf-8"))["locked"] if lock_path else {}
if "v13" in data and "8T_8p0" in data["v13"]:
    c = dict(data["v13"]["8T_8p0"]["cand"])
else:
    c = S.source_defaults("v13", S.VERSIONS["v13"][1])
    c.update(S.locked_values("v13") or {})
f12 = " ".join(f"-DSGEMM_V12_{S.MACRO[k]}={c[k]}" for k in sorted(c))
f13 = " ".join(f"-DSGEMM_V13_{S.MACRO[k]}={c[k]}" for k in sorted(c))
print(f"{f12} {f13}")
print(S.params_str("v12", c))
EOF
    )
    same_flags=$(sed -n '1p' <<< "$same_info")
    same_want=$(sed -n '2p' <<< "$same_info")
    build_custom_dir "$bin_same" "$same_flags" "-DSGEMM_ENABLE_V13_ASM_CTRL=OFF"
    verify_params "$bin_same" omp_ic_jr "$same_want"
    verify_params "$bin_same" omp_ccd "$same_want"
    taskset -c 0-7 "$bin_same/verify" --impl omp_ic_jr,omp_ccd --threads 8 >> "$OUT/verify.log"
    local R0=$(( QUICK == 1 ? 2 : 4 )) PLAN=0 DIAG=0 BENCH="$bin_same/bench" CPUS=0-7 THREADS=8
    paired_compare stepctrl_v13_8p0_same omp_ic_jr omp_ccd
}

run_ctrl_v13_asm() {
    local ctrl_info asm_flags asm_want bin_asm="build/paired-mt-v13asm-$$"
    EXP_TMP+=("$bin_asm")
    ctrl_info=$(python3 - "$LOCKED_MT" <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import search as S

lock_path = sys.argv[1]
data = json.loads(Path(lock_path).read_text(encoding="utf-8"))["locked"] if lock_path else {}
if "v13" in data and "16T_8p8" in data["v13"]:
    c = dict(data["v13"]["16T_8p8"]["cand"])
else:
    c = S.source_defaults("v13", S.VERSIONS["v13"][1])
    c.update(S.locked_values("v13") or {})
c["mr"] = 12
c["nr"] = 32
c["mc"] = S.round_to(c["mc"], 12)
c["nc"] = S.round_to(c["nc"], 32)
c["fence"] = 1
c["pfc"] = 0  # Lock pfc=0 on both sides so ASM vs C microkernel differs solely on inner kernel
flags = " ".join(f"-DSGEMM_V13_{S.MACRO[k]}={c[k]}" for k in sorted(c))
flags += f" -DSGEMM_V9_PREFETCH_A_LINES={c['pfa']} -DSGEMM_V9_PREFETCH_B_LINES={c['pfb']}"
print(flags)
print(S.params_str("v13", c))
EOF
    )
    asm_flags=$(sed -n '1p' <<< "$ctrl_info")
    asm_want=$(sed -n '2p' <<< "$ctrl_info")
    build_custom_dir "$bin_asm" "$asm_flags" "-DSGEMM_ENABLE_V13_ASM_CTRL=ON"
    verify_params "$bin_asm" omp_ccd "$asm_want"
    verify_params "$bin_asm" omp_ccd_asm "$asm_want"
    taskset -c 0-15 "$bin_asm/verify" --impl omp_ccd,omp_ccd_asm --threads 16 >> "$OUT/verify.log"
    local R0=$(( QUICK == 1 ? 2 : 4 )) PLAN=0 DIAG=0 BENCH="$bin_asm/bench" CPUS=0-15 THREADS=16
    paired_compare stepctrl_v13_asm omp_ccd omp_ccd_asm
}

if [[ $CONTROLS == 1 ]]; then
    run_ref_mt_zen
    run_ctrl_v13_8p0_same
    run_ctrl_v13_asm
fi

step_tags=(step10_1t step11_8p0 step11_16t step12_8p0 step12_16t step13_8p0 step13_4p4 step13_16t stepref_mt_512)
[[ $CONTROLS == 1 ]] && step_tags+=(stepref_mt_zen stepctrl_v13_8p0_same stepctrl_v13_asm)

python3 - "$OUT" "${step_tags[@]}" <<'EOF' | tee "$OUT/overview.md"
import csv, os, sys
out, tags = sys.argv[1], sys.argv[2:]
print("| 步骤 | 对比 | N | 进程/对数 | 增益 | 区间 | 判定 |")
print("| :--- | :--- | ---: | ---: | ---: | :--- | :--- |")
for tg in tags:
    p = os.path.join(out, tg, "ci.csv")
    if not os.path.exists(p):
        print(f"| {tg} | — | — | — | — | — | 无结果 |")
        continue
    capped = " （未补齐）" if os.path.exists(os.path.join(out, tg, "CAPPED")) else ""
    for r in csv.DictReader(open(p, newline="", encoding="utf-8")):
        has_ci = bool(r.get("gain")) and bool(r.get("gain_lo")) and bool(r.get("gain_hi"))
        gain_s = f"{100 * float(r['gain']):+.2f}%" if has_ci else "—"
        ci_s = f"[{100 * float(r['gain_lo']):+.2f}%, {100 * float(r['gain_hi']):+.2f}%]" if has_ci else "—"
        freq_warn = " （配对频差超阈值）" if int(r.get("freq_blocks_over") or 0) > 0 else ""
        print(f"| {tg} | {r['base']} → {r['new']} | {r['N']} | {r['processes']} | "
              f"{gain_s} | {ci_s} | {r['verdict']}{capped}{freq_warn} |")
EOF
