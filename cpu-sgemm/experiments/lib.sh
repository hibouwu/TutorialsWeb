# Shared by the experiment scripts (docs/EXPERIMENT_PLAN.md §6). Sourced from the cpu-sgemm
# root after `cd "$(dirname "$0")/.."`; Bash.
#   exp_begin NAME SUBDIR [ARGS...]  preflight (§4.1); output directory $OUT =
#                                    results/<host>/SUBDIR/<stamp>; run.log; environment snapshots
#   exp_build                        build/ (Release, no flag overrides) and $OUT/provenance.txt
#   exp_provenance FILE [BUILD_DIR]  git state, binary hashes, toolchain, sgemm_tuned.h, settings
#   exp_require_locked VERSION...    refuse unless src/sgemm_tuned.h has a section for each
#   freeze_k META                    print the N:K table a process calibrated, for --batch
#   paired_compare TAG BASE NEW      two-stage Tier 2 ABBA/BAAB comparison into $OUT/TAG
#                                    (settings in the variables listed above the function)
# Scripts list their settings in EXP_VARS so provenance.txt records the values used.
source scripts/preflight.sh

# Version -> registered implementation name (src/registry.c).
declare -gA IMPL=(
    [v0]=naive [v1]=ikj_scalar [v2]=blocked_scalar [v2b]=blocked_autovec
    [v3]=avx2_8x8 [v4]=avx2_gotoblas_pack [v5]=avx2_unroll
    [v6]=avx2_prefetch [v7]=avx2_params_tuned [v8]=avx512_params_tuned [v9]=avx512_asm
    [v10]=omp_ic [v11]=omp_shared_b [v12]=omp_ic_jr [v13]=omp_ccd
    [v14]=jit_1t [v15]=omp_jit_ccd [v16]=omp_worksteal
    [v17]=omp_brgemm_splitk [v18]=omp_prepack_nt
)
# bench refuses any placement but one logical CPU per thread on distinct cores.
export OMP_DYNAMIC=${OMP_DYNAMIC:-false} OMP_PLACES=${OMP_PLACES:-cores} \
       OMP_PROC_BIND=${OMP_PROC_BIND:-close}
HOST=$(hostname)  # results/<host>/: fix it with `sudo hostnamectl set-hostname NAME`
EXP_VARS=()
EXP_TMP=()        # directories removed at exit
EXP_INFORMAL=0    # 1: a forced preflight or unlocked defaults; not a formal result

log() { echo "[$(date +%T)] $*"; }

exp_snapshot() {  # $OUT/env-$1.txt and per-CPU interrupt counters (start/end difference)
    local f="$OUT/env-$1.txt" p s hw
    {
        echo "# $(date --iso-8601=seconds)"
        echo "boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null)"
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            echo "${p##*/} $(cat "$p"/scaling_governor "$p"/scaling_min_freq "$p"/scaling_max_freq \
                "$p"/scaling_cur_freq 2>/dev/null | tr '\n' ' ')"
        done
        for s in /sys/class/power_supply/*; do
            echo "${s##*/}: type=$(cat "$s/type" 2>/dev/null) online=$(cat "$s/online" 2>/dev/null)" \
                 "status=$(cat "$s/status" 2>/dev/null)"
        done
        echo "wifi=$(LC_ALL=C nmcli -t -f WIFI radio 2>/dev/null)"
        hw=$(grep -lx k10temp /sys/class/hwmon/hwmon*/name 2>/dev/null | head -1 || true)
        [[ -n $hw ]] && echo "k10temp (mC): $(cat "${hw%/name}"/temp*_input 2>/dev/null | tr '\n' ' ')"
        echo "loadavg: $(cat /proc/loadavg)"
        echo "## processes (top 15 by CPU)"
        ps -eo pid,pcpu,psr,stat,comm --sort=-pcpu | sed -n '1,16p'
    } > "$f" 2>&1
    cat /proc/interrupts > "$OUT/interrupts-$1.txt"
}

exp_end() {
    local rc=${1:-$?}
    [[ -n ${OUT:-} && -d $OUT ]] && exp_snapshot end
    (( ${#EXP_TMP[@]} )) && rm -rf -- "${EXP_TMP[@]}"
    if (( EXP_INFORMAL )); then log "exit $rc; INFORMAL (not a formal result); output in $OUT"
    else log "exit $rc; output in $OUT"; fi
    return "$rc"
}

exp_begin() {
    local name=$1 sub=$2
    shift 2
    EXP_CMD="$0${*:+ $*}"
    measurement_preflight "$name"
    (( PREFLIGHT_FAILED )) && EXP_INFORMAL=1
    if [[ -n ${EXP_OUT:-} ]]; then
        OUT=$EXP_OUT
    else
        OUT=results/$HOST/$sub/$(date +%Y%m%d-%H%M%S)
        [[ ${QUICK:-0} == 1 ]] && OUT+=-QUICK
        (( PREFLIGHT_FAILED )) && OUT+=-FORCED
    fi
    mkdir -p "$OUT"
    exec > >(tee -a "$OUT/run.log") 2>&1
    log "$name: output in $OUT"
    cp -- "$0" "$OUT/"
    exp_snapshot start
    trap exp_end EXIT
}

exp_provenance() {
    local f=$1 b=${2:-build} v x
    {
        echo "date: $(date --iso-8601=seconds)"
        echo "host: $HOST"
        echo "command: ${EXP_CMD:-?}"
        echo "informal: $EXP_INFORMAL (preflight failed: $PREFLIGHT_FAILED)"
        for v in "${EXP_VARS[@]}"; do echo "setting $v=${!v-}"; done
        env | grep -E '^OMP_' | sort | sed 's/^/env /'
        echo "git HEAD: $(git rev-parse HEAD)"
        echo "git status (cpu-sgemm):"
        git status --short -- . | sed 's/^/  /'
        echo "git diff --stat HEAD:"
        git diff --stat HEAD -- . | sed 's/^/  /'
        echo "untracked files (sha256):"
        git ls-files -z --others --exclude-standard -- . | xargs -0r sha256sum | sed 's/^/  /'
        for x in bench verify; do echo "$x sha256: $(sha256sum "$b/$x" | cut -d' ' -f1)"; done
        echo "build dir: $b"
        grep -E '^(CMAKE_BUILD_TYPE|CMAKE_C_FLAGS|CMAKE_C_COMPILER|SGEMM_LIBRARY_[a-z]+):' \
            "$b/CMakeCache.txt" | sed 's/^/  /'
        echo "compiler: $(cc --version | head -1)"
        echo "kernel: $(uname -r)"
        echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
        echo "microcode: $(grep -m1 microcode /proc/cpuinfo | cut -d: -f2-)"
        echo "nmi_watchdog: $(cat /proc/sys/kernel/nmi_watchdog)" \
             "perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)"
        echo "--- src/sgemm_tuned.h"
        cat src/sgemm_tuned.h
    } > "$f" 2>&1
    git diff HEAD --binary -- . > "${f%/*}/uncommitted.patch"
}

exp_build() {
    log "building build/ (Release, no flag overrides)"
    if ! { cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
                 -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF &&
           cmake --build build -j; } > "$OUT/build.log" 2>&1; then
        tail -30 "$OUT/build.log"
        log "build failed (full log: $OUT/build.log)"
        exit 1
    fi
    exp_provenance "$OUT/provenance.txt" build
}

exp_require_locked() {  # versions with parameters must have a section in src/sgemm_tuned.h
    local v
    local -a missing=()
    for v; do  # v2 and v2b are locked separately (SGEMM_V2_BS, SGEMM_V2B_BS); v14 is runtime JIT
        case $v in v0 | v1 | v1[4-8]) continue ;; esac
        # The section must name the version's current implementation: an archived lock such as
        # "BEGIN v2: blocked" is not a lock of blocked_scalar, and it would still be compiled in.
        if grep -q "^/\* BEGIN $v: ${IMPL[$v]};" src/sgemm_tuned.h; then
            # Fields, values and shape (scripts/search.py locked_values) for searched versions.
            if [[ $v =~ ^v([2-9]|2b|1[0-3])$ ]]; then python3 scripts/tuned_flags.py "$v" > /dev/null || exit 1; fi
        elif grep -q "^/\* BEGIN $v:" src/sgemm_tuned.h; then
            echo "src/sgemm_tuned.h: the $v section is not for ${IMPL[$v]}; remove it or search $v again" >&2
            exit 1
        else
            missing+=("$v")
        fi
    done
    (( ${#missing[@]} )) || return 0
    missing=($(printf '%s\n' "${missing[@]}" | sort -u))
    echo "parameters not locked yet: ${missing[*]} (run experiments/search.sh for each first)" >&2
    if [[ ${ALLOW_DEFAULTS:-0} == 1 ]]; then
        echo "ALLOW_DEFAULTS=1: using the source defaults; this is not a formal result" >&2
        EXP_INFORMAL=1
    else
        echo "or set ALLOW_DEFAULTS=1 for an informal run with the source defaults" >&2
        exit 1
    fi
}

freeze_k() {  # freeze_k META: the common K per size/shape that one process calibrated
    python3 - "$1" <<'EOF'
import json, sys
ks = {}
for e in json.load(open(sys.argv[1]))["batch"]:
    if ks.setdefault(e["N"], e["K"]) != e["K"]:
        sys.exit(f"N={e['N']}: labels calibrated different K")
key_fn = lambda kv: (0, kv[0], "") if isinstance(kv[0], int) else (1, 0, str(kv[0]))
print(",".join(f"{n}:{k}" for n, k in sorted(ks.items(), key=key_fn)))
EOF
}

# ---- Tier 2 paired comparison (METHODOLOGY §5.1, §5.3; the two-stage procedure of exp06) -----
# Settings: CPUS, THREADS, SIZES, CONFIDENCE, R0 (starting processes), MAX_SESSIONS, BLOCKS
# (ABBA/BAAB blocks per process), BATCH (auto: process 1 calibrates and its K is frozen for the
# rest of the comparison; or a frozen N:K table), THRESHOLD, PLAN_GAIN (optional), COMPARISONS
# (optional Bonferroni M, given to tier2_ci.py for the plan and the intervals), DIAG (1: add a
# K=1 PMU-off stream for the §5.2 distribution diagnosis), DIAG_REPS, BENCH_EXTRA (extra bench
# options, e.g. a shorter --reps in a smoke test), BENCH (default build/bench), PLAN (1; 0: run
# only the R0 processes, for a contour such as an internal control).
# R0 processes run first (sizes forward in odd processes, reverse in even ones); the blind plan
# (tier2_ci.py --plan-only: s_R and processes needed, no effect shown) then fixes the total once,
# capped at MAX_SESSIONS, and the missing processes run with the same sizes and K table.
paired_compare() {
    local tag=$1 base=$2 new=$3 s need target plan rc=0
    _pc_dir=$OUT/$tag _pc_impls=$base,$new _pc_batch=$BATCH _pc_session=${OUT##*/}-$tag
    _pc_rev=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
    _pc_metas=()
    mkdir -p "$_pc_dir"
    local -a ci=(--base "${base##*:}" --new "${new##*:}" --confidence "$CONFIDENCE" --threshold "$THRESHOLD")
    [[ -n ${PLAN_GAIN:-} ]] && ci+=(--plan-gain "$PLAN_GAIN")
    # Bonferroni M: in the shared array, so the blind plan and the final intervals use the same M.
    [[ -n ${COMPARISONS:-} ]] && ci+=(--comparisons "$COMPARISONS")
    log "$tag: $base vs $new, sizes $SIZES, $R0 starting processes (cap $MAX_SESSIONS)"
    for ((s = 1; s <= R0; ++s)); do _paired_process "$s"; done
    target=$R0
    if [[ ${PLAN:-1} == 1 ]]; then
        # Blind plan; exit status 2 (a size without two complete processes) stops the script.
        plan=$(python3 scripts/tier2_ci.py "$_pc_dir/raw.csv" --meta "${_pc_metas[@]}" "${ci[@]}" --plan-only)
        echo "$plan" | tee "$_pc_dir/plan.txt"
        need=${plan##*processes_needed_max=}
    else
        need=$R0
    fi
    if [[ $need == none ]] || (( need > MAX_SESSIONS )); then
        echo "warning: $tag: the plan needs $need processes > MAX_SESSIONS=$MAX_SESSIONS; not" \
             "extending. The between-process spread is unusually large: look for between-process" \
             "modes or interference (METHODOLOGY §5.2) before trusting this comparison." >&2
        echo "plan needs $need > MAX_SESSIONS=$MAX_SESSIONS: not extended" > "$_pc_dir/CAPPED"
    elif (( need > R0 )); then
        target=$(( need + need % 2 ))  # an even total keeps the two size orders balanced
        (( target > MAX_SESSIONS )) && target=$need
        log "$tag: extending from $R0 to $target processes"
    fi
    for ((s = R0 + 1; s <= target; ++s)); do _paired_process "$s"; done
    rc=0
    python3 scripts/tier2_ci.py "$_pc_dir/raw.csv" --meta "${_pc_metas[@]}" "${ci[@]}" \
        --csv "$_pc_dir/ci.csv" > "$_pc_dir/ci.txt" 2>&1 || rc=$?
    cat "$_pc_dir/ci.txt"
    if (( rc != 0 )); then
        if [[ $rc == 2 && ${PLAN:-1} == 0 && ${STRICT_CI:-0} == 0 ]]; then
            echo "warning: $tag (contour, PLAN=0): tier2_ci.py exit $rc (see $_pc_dir/ci.txt); continuing" >&2
        else
            echo "error: $tag: tier2_ci.py exit $rc (see $_pc_dir/ci.txt)" >&2
        fi
    fi
    if [[ ${DIAG:-1} == 1 ]]; then
        log "$tag: K=1 PMU-off diagnosis stream ($DIAG_REPS reps)"
        local -a diag_env=()
        if [[ ",$_pc_impls," == *,openblas,* || ",$_pc_impls," == *,openblas:* ]]; then
            diag_env=(env "OPENBLAS_CORETYPE=${OPENBLAS_CORETYPE:-Cooperlake}")
        fi
        # shellcheck disable=SC2086
        "${diag_env[@]}" taskset -c "$CPUS" "${BENCH:-build/bench}" --impl "$_pc_impls" --design abba --blocks 1 \
            --batch 1 --pmu off ${BENCH_EXTRA:-} --warmup 1 --reps "$DIAG_REPS" --sizes "$SIZES" --threads "$THREADS" \
            --session "$_pc_session-k1" --raw "$_pc_dir/k1-raw.csv" --meta "$_pc_dir/k1-meta.json" \
            > "$_pc_dir/k1.txt"
    fi
    (( rc == 0 || (rc == 2 && ${PLAN:-1} == 0 && ${STRICT_CI:-0} == 0) )) || return "$rc"
    if [[ ${STRICT_CI:-0} == 1 && ! -s "$_pc_dir/ci.csv" ]]; then
        echo "error: $tag: missing or empty $_pc_dir/ci.csv" >&2
        return 1
    fi
}

_paired_process() {
    local s=$1 sizes=$SIZES meta=$_pc_dir/meta-$1.json
    (( s % 2 )) || sizes=$_pc_rev
    _pc_metas+=("$meta")
    local -a ob_env=()
    local expect_ob_core=""
    if [[ ",$_pc_impls," == *,openblas,* || ",$_pc_impls," == *,openblas:* ]]; then
        expect_ob_core=${OPENBLAS_CORETYPE:-Cooperlake}
        ob_env=(env "OPENBLAS_CORETYPE=$expect_ob_core")
    fi
    # shellcheck disable=SC2086  # BENCH_EXTRA is a list of options
    "${ob_env[@]}" timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
        taskset -c "$CPUS" "${BENCH:-build/bench}" --impl "$_pc_impls" --design abba --blocks "$BLOCKS" \
        --batch "$_pc_batch" --sizes "$sizes" --threads "$THREADS" ${BENCH_EXTRA:-} \
        --session "$_pc_session" --raw "$_pc_dir/raw.csv" --csv "$_pc_dir/summary.csv" \
        --meta "$meta" > "$_pc_dir/bench-$s.txt"
    if [[ -n $expect_ob_core ]]; then
        python3 - "$meta" "$expect_ob_core" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1], encoding="utf-8"))
cfg = str(m.get("openblas_config", ""))
if sys.argv[2].lower() not in cfg.lower():
    sys.exit(f"{sys.argv[1]}: expected OPENBLAS_CORETYPE={sys.argv[2]!r} in openblas_config={cfg!r}")
EOF
    fi
    if [[ $_pc_batch == auto ]]; then
        # Freeze process 1's calibrated K: per-process auto K can land on either side of a
        # boundary and would split the processes into separate configuration groups.
        _pc_batch=$(freeze_k "$meta")
        echo "$_pc_batch" > "$_pc_dir/k-table.txt"
        log "K frozen from process 1 for the rest of this comparison: --batch $_pc_batch"
    fi
}

# ---- Interleaved independent-process paired comparison vs OPENBLAS_CORETYPE=Zen MT -------------
# OpenBLAS reads OPENBLAS_CORETYPE once per process at library init, so comparing against
# multi-threaded Zen OpenBLAS uses R0 alternating (Zen, New) / (New, Zen) process pairs with a
# common frozen K table and writes a standard 24-column ci.csv compatible with tier2_ci.py.
# Usage: paired_compare_zen_mt TAG NEW_IMPL [NEW_ISA]
paired_compare_zen_mt() {
    local tag=$1 new_spec=$2 new_isa=${3:-avx512}
    local d=$OUT/$tag new_lab=${new_spec##*:} bin=${BENCH:-build/bench}
    local rev p sz ktable
    rev=$(tr , '\n' <<< "$SIZES" | tac | paste -sd, -)
    mkdir -p "$d"
    local -a new_env=()
    [[ $new_isa != "-" && -n $new_isa ]] && new_env=(env "SGEMM_JIT_ISA=$new_isa")

    log "$tag: openblas_zen_mt (OPENBLAS_CORETYPE=Zen) vs $new_spec (isa=$new_isa), sizes $SIZES, $R0 pairs"
    # Calibrate common K table on new_spec so both processes execute identical batch K.
    # shellcheck disable=SC2086
    "${new_env[@]}" timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
        taskset -c "$CPUS" "$bin" --impl "$new_spec" --design rounds --blocks 1 \
        --sizes "$SIZES" --threads "$THREADS" ${BENCH_EXTRA:-} --warmup 1 --reps 1 \
        --meta "$d/cal-meta.json" > "$d/cal.txt"
    ktable=$(freeze_k "$d/cal-meta.json")
    echo "$ktable" > "$d/k-table.txt"

    for ((p = 1; p <= R0; ++p)); do
        if (( p % 2 )); then sz=$SIZES; else sz=$rev; fi
        if (( p % 2 )); then
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Zen timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
                taskset -c "$CPUS" "$bin" --impl "openblas:openblas_zen_mt" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" \
                --threads "$THREADS" ${BENCH_EXTRA:-} --session "${tag}-p${p}-zen" \
                --raw "$d/raw-zen.csv" --csv "$d/summary-zen.csv" \
                --meta "$d/meta-zen-${p}.json" > "$d/bench-zen-${p}.txt"
            # shellcheck disable=SC2086
            "${new_env[@]}" timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
                taskset -c "$CPUS" "$bin" --impl "$new_spec" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" \
                --threads "$THREADS" ${BENCH_EXTRA:-} --session "${tag}-p${p}-new" \
                --raw "$d/raw-new.csv" --csv "$d/summary-new.csv" \
                --meta "$d/meta-new-${p}.json" > "$d/bench-new-${p}.txt"
        else
            # shellcheck disable=SC2086
            "${new_env[@]}" timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
                taskset -c "$CPUS" "$bin" --impl "$new_spec" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" \
                --threads "$THREADS" ${BENCH_EXTRA:-} --session "${tag}-p${p}-new" \
                --raw "$d/raw-new.csv" --csv "$d/summary-new.csv" \
                --meta "$d/meta-new-${p}.json" > "$d/bench-new-${p}.txt"
            # shellcheck disable=SC2086
            OPENBLAS_CORETYPE=Zen timeout --kill-after=15s "${BENCH_TIMEOUT_S:-900}s" \
                taskset -c "$CPUS" "$bin" --impl "openblas:openblas_zen_mt" \
                --design rounds --blocks "$BLOCKS" --batch "$ktable" --sizes "$sz" \
                --threads "$THREADS" ${BENCH_EXTRA:-} --session "${tag}-p${p}-zen" \
                --raw "$d/raw-zen.csv" --csv "$d/summary-zen.csv" \
                --meta "$d/meta-zen-${p}.json" > "$d/bench-zen-${p}.txt"
        fi
    done

    if [[ ${DIAG:-0} == 1 ]]; then
        log "$tag: K=1 PMU-off diagnosis streams ($DIAG_REPS reps)"
        # shellcheck disable=SC2086
        OPENBLAS_CORETYPE=Zen taskset -c "$CPUS" "$bin" --impl "openblas:openblas_zen_mt" \
            --design rounds --blocks 1 --batch 1 --pmu off ${BENCH_EXTRA:-} --warmup 1 --reps "$DIAG_REPS" \
            --sizes "$SIZES" --threads "$THREADS" --session "${tag}-k1-zen" \
            --raw "$d/k1-zen-raw.csv" --meta "$d/k1-zen-meta.json" > "$d/k1-zen.txt"
        # shellcheck disable=SC2086
        "${new_env[@]}" taskset -c "$CPUS" "$bin" --impl "$new_spec" \
            --design rounds --blocks 1 --batch 1 --pmu off ${BENCH_EXTRA:-} --warmup 1 --reps "$DIAG_REPS" \
            --sizes "$SIZES" --threads "$THREADS" --session "${tag}-k1-new" \
            --raw "$d/k1-new-raw.csv" --meta "$d/k1-new-meta.json" > "$d/k1-new.txt"
    fi

    python3 - "$d" "$R0" "$THREADS" "$SIZES" "$new_lab" "$new_isa" "$CONFIDENCE" "$THRESHOLD" "${COMPARISONS:-1}" "$CPUS" "$BLOCKS" "$ktable" <<'EOF' | tee "$d/ci.txt"
import csv, json, math, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import tier2_ci as T

def expand_cpuset(spec):
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out

d = Path(sys.argv[1])
npairs, threads = int(sys.argv[2]), int(sys.argv[3])
req_sizes = [x for x in sys.argv[4].split(",") if x]
new_lab, new_isa = sys.argv[5], sys.argv[6]
conf, thr, comps = float(sys.argv[7]), float(sys.argv[8]), int(sys.argv[9])
want_cpus = expand_cpuset(sys.argv[10])
want_blocks = int(sys.argv[11])
frozen_kt = {item.split(":", 1)[0]: int(item.split(":", 1)[1]) for item in sys.argv[12].split(",") if item}

zen_ids, new_ids = {}, {}
params_seen = {}
for p in range(1, npairs + 1):
    mz = json.load(open(d / f"meta-zen-{p}.json", encoding="utf-8"))
    mn = json.load(open(d / f"meta-new-{p}.json", encoding="utf-8"))
    for side, m in (("zen", mz), ("new", mn)):
        ps = m.get("placement_start", {})
        if m.get("threads") != threads or ps.get("kind") != "pinned_1to1":
            sys.exit(f"{d.name} pair {p} ({side}): invalid threads/placement in meta")
        if m.get("placement_changed"):
            sys.exit(f"{d.name} pair {p} ({side}): thread placement changed during run")
        if expand_cpuset(ps.get("allowed_union", "")) != want_cpus:
            sys.exit(f"{d.name} pair {p} ({side}): allowed_union={ps.get('allowed_union')!r} != {sys.argv[10]!r}")
    if "Zen" not in mz.get("openblas_config", "") or (threads > 1 and mz.get("openblas_parallel_mode") != 2):
        sys.exit(f"{d.name} pair {p}: OPENBLAS_CORETYPE=Zen MT verification failed ({mz.get('openblas_config')!r})")
    if mz.get("epilogue") != mn.get("epilogue"):
        sys.exit(f"{d.name} pair {p}: epilogue mismatch zen={mz.get('epilogue')!r} vs new={mn.get('epilogue')!r}")
    bz = {str(e["N"]): int(e["K"]) for e in mz.get("batch", [])}
    bn = {str(e["N"]): int(e["K"]) for e in mn.get("batch", [])}
    if bz != frozen_kt or bn != frozen_kt:
        sys.exit(f"{d.name} pair {p}: frozen batch K mismatch (frozen={frozen_kt}, zen={bz}, new={bn})")
    p_new = {c["label"]: c.get("params", "-") for c in mn.get("candidates", [])}.get(new_lab, "-")
    if "fallback-scalar" in str(p_new):
        sys.exit(f"{d.name} pair {p}: {new_lab} degraded to scalar fallback ({p_new!r})")
    if new_isa not in ("-", "") and not str(p_new).startswith(f"jit-{new_isa}"):
        sys.exit(f"{d.name} pair {p}: {new_lab} expected jit-{new_isa}, got {p_new!r}")
    params_seen[p_new] = params_seen.get(p_new, 0) + 1
    zen_ids[p] = mz["run_id"]
    new_ids[p] = mn["run_id"]

def index_summary(path, exp_ids, exp_lab):
    out = {}
    for r in csv.DictReader(open(path, newline="", encoding="utf-8")):
        p = int(r["session_id"].rsplit("-p", 1)[1].split("-", 1)[0])
        n = r["N"]
        if r["run_id"] != exp_ids[p] or r["label"] != exp_lab:
            sys.exit(f"{path}: run_id/label mismatch at pair {p} N={n}")
        if (p, n) in out:
            sys.exit(f"{path}: duplicate row for pair={p}, N={n}")
        out[(p, n)] = r
    return out

zmap = index_summary(d / "summary-zen.csv", zen_ids, "openblas_zen_mt")
nmap = index_summary(d / "summary-new.csv", new_ids, new_lab)

alpha = (1.0 - conf) / comps
fields = ["base", "new", "N", "threads", "config", "processes", "blocks", "dropped",
          "speedup", "gain", "gain_lo", "gain_hi", "s_process", "confidence", "comparisons",
          "threshold", "verdict", "processes_needed_detect", "processes_needed_superior",
          "freq_blocks_checked", "freq_blocks_over", "freq_ratio_median",
          "per_process_gain", "dropped_detail"]
rows_out = []
p_desc = "; ".join(f"{k}({v}p)" for k, v in sorted(params_seen.items()))
print(f"base=openblas_zen_mt  new={new_lab}  threshold={thr:.3%}  confidence={conf:.0%}  unit=process_pair  params={p_desc}")

for n in req_sizes:
    deltas, frs, per_p = [], [], []
    for p in range(1, npairs + 1):
        rz, rn = zmap.get((p, n)), nmap.get((p, n))
        if not rz or not rn:
            sys.exit(f"{d.name}: missing pair {p} for N={n}")
        if int(rz.get("samples", 0)) < want_blocks or int(rn.get("samples", 0)) < want_blocks:
            sys.exit(f"{d.name}: incomplete samples at pair {p} N={n} (want >= {want_blocks})")
        tz, tn = float(rz["median_s"]), float(rn["median_s"])
        if not (tz > 0.0 and tn > 0.0):
            sys.exit(f"{d.name}: non-positive median_s at pair {p} N={n}")
        dl = math.log(tz) - math.log(tn)
        deltas.append(dl)
        per_p.append(f"p{p}:{math.expm1(dl):+.4%}")
        frz, frn = rz.get("freq_ratio", ""), rn.get("freq_ratio", "")
        if frz not in ("", "nan") and frn not in ("", "nan"):
            fz, fn = float(frz), float(frn)
            if fz > 0.0 and math.isfinite(fz) and math.isfinite(fn):
                frs.append(fn / fz - 1.0)
    r = len(deltas)
    if r < 2:
        sys.exit(f"{d.name}: N={n} has fewer than 2 valid pairs ({r})")
    mean_d = statistics.fmean(deltas)
    sd = statistics.stdev(deltas)
    tq = T.t_ppf(1.0 - alpha / 2.0, r - 1)
    lo_d, hi_d = mean_d - tq * sd / math.sqrt(r), mean_d + tq * sd / math.sqrt(r)
    gain, lo, hi = math.expm1(mean_d), math.expm1(lo_d), math.expm1(hi_d)
    code, why = T.verdict(lo, hi, thr)
    over = sum(abs(x) >= 0.0025 for x in frs)
    print(f"  N={n} pairs={r} speedup={math.exp(mean_d):.5f} gain={gain:+.3%} [{lo:+.3%}, {hi:+.3%}] verdict={code} ({why}) freq_over={over}/{len(frs)}")
    rows_out.append({
        "base": "openblas_zen_mt", "new": new_lab, "N": n, "threads": threads,
        "config": f"interleaved_zen_mt threads={threads} isa={new_isa} params={p_desc}",
        "processes": r, "blocks": r, "dropped": 0,
        "speedup": f"{math.exp(mean_d):.6f}", "gain": f"{gain:.6f}",
        "gain_lo": f"{lo:.6f}", "gain_hi": f"{hi:.6f}", "s_process": f"{sd:.6f}",
        "confidence": conf, "comparisons": comps, "threshold": thr,
        "verdict": code, "processes_needed_detect": "", "processes_needed_superior": "",
        "freq_blocks_checked": len(frs), "freq_blocks_over": over,
        "freq_ratio_median": f"{statistics.median(frs):.6f}" if frs else "",
        "per_process_gain": "; ".join(per_p), "dropped_detail": "",
    })

with open(d / "ci.csv", "w", newline="", encoding="utf-8") as cf:
    w = csv.DictWriter(cf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows_out)
EOF
    if [[ ${STRICT_CI:-0} == 1 && ! -s "$d/ci.csv" ]]; then
        echo "error: $tag: missing or empty $d/ci.csv" >&2
        return 1
    fi
}
