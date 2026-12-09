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
        hw=$(grep -lx k10temp /sys/class/hwmon/hwmon*/name 2>/dev/null | head -1)
        [[ -n $hw ]] && echo "k10temp (mC): $(cat "${hw%/name}"/temp*_input 2>/dev/null | tr '\n' ' ')"
        echo "loadavg: $(cat /proc/loadavg)"
        echo "## processes (top 15 by CPU)"
        ps -eo pid,pcpu,psr,stat,comm --sort=-pcpu | head -16
    } > "$f" 2>&1
    cat /proc/interrupts > "$OUT/interrupts-$1.txt"
}

exp_end() {
    local rc=$?
    [[ -n ${OUT:-} && -d $OUT ]] && exp_snapshot end
    (( ${#EXP_TMP[@]} )) && rm -rf -- "${EXP_TMP[@]}"
    if (( EXP_INFORMAL )); then log "exit $rc; INFORMAL (not a formal result); output in $OUT"
    else log "exit $rc; output in $OUT"; fi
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
    for v; do  # v2 and v2b are locked separately (SGEMM_V2_BS, SGEMM_V2B_BS)
        case $v in v0 | v1) continue ;; esac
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

freeze_k() {  # freeze_k META: the common K per size that one process calibrated
    python3 - "$1" <<'EOF'
import json, sys
ks = {}
for e in json.load(open(sys.argv[1]))["batch"]:
    if ks.setdefault(e["N"], e["K"]) != e["K"]:
        sys.exit("N=%d: labels calibrated different K" % e["N"])
print(",".join(f"{n}:{k}" for n, k in sorted(ks.items())))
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
    local -a ci=(--base "$base" --new "$new" --confidence "$CONFIDENCE" --threshold "$THRESHOLD")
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
        if [[ ${PLAN:-1} == 0 ]]; then
            echo "warning: $tag (contour, PLAN=0): tier2_ci.py exit $rc (see $_pc_dir/ci.txt); continuing" >&2
        else
            echo "error: $tag: tier2_ci.py exit $rc (see $_pc_dir/ci.txt)" >&2
        fi
    fi
    if [[ ${DIAG:-1} == 1 ]]; then
        log "$tag: K=1 PMU-off diagnosis stream ($DIAG_REPS reps)"
        taskset -c "$CPUS" "${BENCH:-build/bench}" --impl "$_pc_impls" --design abba --blocks 1 \
            --batch 1 --pmu off --reps "$DIAG_REPS" --sizes "$SIZES" --threads "$THREADS" \
            --session "$_pc_session-k1" --raw "$_pc_dir/k1-raw.csv" --meta "$_pc_dir/k1-meta.json" \
            > "$_pc_dir/k1.txt"
    fi
    (( rc == 0 || ${PLAN:-1} == 0 )) || return "$rc"
}

_paired_process() {
    local s=$1 sizes=$SIZES meta=$_pc_dir/meta-$1.json
    (( s % 2 )) || sizes=$_pc_rev
    _pc_metas+=("$meta")
    # shellcheck disable=SC2086  # BENCH_EXTRA is a list of options
    taskset -c "$CPUS" "${BENCH:-build/bench}" --impl "$_pc_impls" --design abba --blocks "$BLOCKS" \
        --batch "$_pc_batch" --sizes "$sizes" --threads "$THREADS" ${BENCH_EXTRA:-} \
        --session "$_pc_session" --raw "$_pc_dir/raw.csv" --csv "$_pc_dir/summary.csv" \
        --meta "$meta" > "$_pc_dir/bench-$s.txt"
    if [[ $_pc_batch == auto ]]; then
        # Freeze process 1's calibrated K: per-process auto K can land on either side of a
        # boundary and would split the processes into separate configuration groups.
        _pc_batch=$(freeze_k "$meta")
        echo "$_pc_batch" > "$_pc_dir/k-table.txt"
        log "K frozen from process 1 for the rest of this comparison: --batch $_pc_batch"
    fi
}
