#!/usr/bin/env bash
# Preliminary experiments (预实验, docs/METHODOLOGY.md §6.1): run once before the formal
# experiments, and again after a change to the measurement code, build, policy or isolation.
#   freq      frequency stability: 5 configurations x 65 s with a per-second frequency sampler
#   aa        A/A zero check: 1T and 8T, 12 processes each; freezes the common K tables
#   aa-order  (optional) A/A list-order test: 8T, 24 + 24 processes with the list order alternated
# The link check is run by hand (bench --pmu-coverage / --empty-window, pmu_offset.py); the
# isolation decision is skipped, so the default stays ordinary scheduling.
#
# Run from cpu-sgemm with the frequency locked, in a plain terminal without VS Code, IDE agents
# or Claude Code, through scripts/measure.sh (WiFi off for the duration, back on afterwards):
#   scripts/measure.sh bash scripts/prelim/run.sh                 # freq + aa, about 25 minutes
#   ONLY=freq     scripts/measure.sh bash scripts/prelim/run.sh   # about 8 minutes
#   ONLY=aa       scripts/measure.sh bash scripts/prelim/run.sh   # about 17 minutes
#   ONLY=aa-order scripts/measure.sh bash scripts/prelim/run.sh   # about 7 minutes
# Everything is kept in results/prelim/<stamp>-<mode>/: run.log (full output), raw/meta of every
# run, environment and interrupt snapshots, a per-second process monitor and the analyses.
# QUICK=1: a few-second smoke test of the script itself (not a result).
set -uo pipefail
ONLY=${ONLY:-}
case $ONLY in "" | freq | aa | aa-order) ;; *) echo "ONLY must be freq, aa or aa-order" >&2; exit 2 ;; esac
# Block suspend and idle actions for the whole run (released automatically at exit).
if [[ -z ${PRELIM_INHIBITED:-} ]] && command -v systemd-inhibit >/dev/null; then
    PRELIM_INHIBITED=1 exec systemd-inhibit --what=sleep:idle --why="cpu-sgemm preliminary experiments" \
        --mode=block bash "$0" "$@"
fi

cd "$(dirname "$0")/../.."
H=scripts/prelim
QUICK=${QUICK:-0}
G="results/prelim/$(date +%Y%m%d-%H%M%S)-${ONLY:-full}"
[[ $QUICK == 1 ]] && G="${G}-QUICK"
mkdir -p "$G"
exec > >(tee "$G/run.log") 2>&1
if [[ $QUICK == 1 ]]; then SECS=3; R0=2; R_ORDER=2; COOL=1; SETTLE=1; SZ1=256,512; SZ8=512
else SECS=65; R0=12; R_ORDER=24; COOL=20; SETTLE=30; SZ1=256,512,1024,2048; SZ8=1024,2048; fi
export OMP_DYNAMIC=false OMP_PLACES=cores OMP_PROC_BIND=close
MON_CPU=31                          # monitors run on the sibling of core 15
hwmon=$(grep -lx k10temp /sys/class/hwmon/hwmon*/name 2>/dev/null | head -1); hwmon=${hwmon%/name}

log() { echo "[$(date +%T)] $*"; }
failed=()
step() {  # step NAME CMD...: run, log the exit code, keep going on failure
    local name=$1; shift
    log "BEGIN $name"
    "$@"; local rc=$?
    log "END   $name rc=$rc"
    (( rc == 0 )) || failed+=("$name(rc=$rc)")
    return 0
}

snapshot() {  # environment snapshot to $G/env-$1.txt
    local f="$G/env-$1.txt"
    {
        echo "# $(date --iso-8601=seconds)"
        echo "boost=$(cat /sys/devices/system/cpu/cpufreq/boost)"
        for p in /sys/devices/system/cpu/cpufreq/policy*; do
            echo "${p##*/} $(cat "$p"/scaling_governor "$p"/scaling_min_freq "$p"/scaling_max_freq \
                "$p"/energy_performance_preference "$p"/scaling_cur_freq | tr '\n' ' ')"
        done
        echo "ac_online=$(cat /sys/class/power_supply/ACAD/online)"
        echo "wifi=$(LC_ALL=C nmcli -t -f WIFI radio 2>/dev/null) battery=$(cat /sys/class/power_supply/BAT1/status 2>/dev/null)"
        echo "temps Tctl/Tccd1/Tccd2 (mC): $(cat "$hwmon"/temp{1,3,4}_input 2>/dev/null | tr '\n' ' ')"
        echo "loadavg: $(cat /proc/loadavg)"
        echo "uptime: $(uptime)"
        echo "## processes (top 25 by CPU)"
        ps -eo pid,pcpu,psr,stat,comm --sort=-pcpu | head -26
    } > "$f"
    # Per-CPU interrupt and softirq counters (irqbalance moves IRQs between CPUs): the
    # start/end difference shows which CPUs took interrupts during the run.
    cat /proc/interrupts > "$G/interrupts-$1.txt"
    cat /proc/softirqs > "$G/softirqs-$1.txt"
    for i in /proc/irq/[0-9]*; do
        printf '%s %s\n' "${i##*/}" "$(cat "$i/effective_affinity_list" 2>/dev/null)"
    done > "$G/irq-affinity-$1.txt"
}

# ---- preflight -----------------------------------------------------------------------
log "output directory: $G"
cp -- "$0" "$G/run.sh"
{
    echo "git HEAD: $(git rev-parse HEAD)"
    git status --short -- .
    git diff --stat HEAD -- .
    echo "bench sha256: $(sha256sum build/bench | cut -d' ' -f1)"
    echo "verify sha256: $(sha256sum build/verify | cut -d' ' -f1)"
} > "$G/provenance.txt" 2>&1
snapshot start
source scripts/preflight.sh
measurement_preflight prelim        # §4.1 conditions; exits unless FORCE=1

taskset -c $MON_CPU python3 "$H/procmon.py" "$G/procmon.csv" & mon=$!
trap 'kill $mon 2>/dev/null' EXIT
log "process monitor pid $mon on CPU $MON_CPU; settling ${SETTLE}s (do not use the desktop until the end)"
sleep "$SETTLE"

step verify taskset -c 2 ./build/verify --impl avx2_unroll,avx2_prefetch,openblas --threads 1

# ---- frequency stability (ONLY=freq) ---------------------------------------------------
freq() {
    local tag=$1 cpus=$2 t=$3 n=$4
    taskset -c $MON_CPU python3 "$H/sampler.py" "$G/freq-$tag-sampler.csv" & local sp=$!
    taskset -c "$cpus" ./build/bench --impl openblas --threads "$t" --sizes "$n" --batch 1 \
        --blocks 1 --warmup 2 --reps 100000 --max-seconds "$SECS" \
        --raw "$G/freq-$tag-raw.csv" --meta "$G/freq-$tag-meta.json" > "$G/freq-$tag.txt" 2>&1
    local rc=$?
    kill $sp; wait $sp 2>/dev/null
    grep -E "^openblas|placement=" "$G/freq-$tag.txt"
    sleep "$COOL"
    return $rc
}
if [[ -z $ONLY || $ONLY == freq ]]; then
    step "freq 1T"      freq 1T 2 1 2048
    step "freq 8T-8p0"  freq 8T-8p0 0-7 8 2048
    step "freq 8T-0p8"  freq 8T-0p8 8-15 8 2048
    step "freq 8T-4p4"  freq 8T-4p4 0-3,8-11 8 2048
    step "freq 16T"     freq 16T 0-15 16 3072
    step "freq report"  bash -c "set -o pipefail; python3 -B '$H/freq_report.py' '$G' | tee '$G/freq-report.txt'"
fi

# ---- A/A zero check (ONLY=aa) ------------------------------------------------------------
# K is frozen once per configuration from the fastest real candidate (bench's ABBA auto picks
# it; 1T uses the step-06 pair avx2_unroll/avx2_prefetch), then every A/A process uses that table.
aa_cal() {
    local tag=$1 cpus=$2 t=$3 sizes=$4 impl=$5
    taskset -c "$cpus" ./build/bench --impl "$impl" --design abba --blocks 1 --reps 3 --warmup 2 \
        --sizes "$sizes" --threads "$t" --meta "$G/aa-cal-$tag-meta.json" > "$G/aa-cal-$tag.txt" 2>&1 &&
    python3 "$H/freeze_k.py" "$G/aa-cal-$tag-meta.json" > "$G/aa-ktable-$tag.txt" &&
    log "K table $tag: $(cat "$G/aa-ktable-$tag.txt")"
}
aa_zero() {
    local tag=$1 cpus=$2 t=$3 sizes=$4 impl=$5 k s ord rc=0
    k=$(cat "$G/aa-ktable-$tag.txt") || return 1
    local rev; rev=$(tr , '\n' <<< "$sizes" | tac | paste -sd, -)
    for ((s = 1; s <= R0; ++s)); do
        ord=$sizes; (( s % 2 == 0 )) && ord=$rev
        taskset -c "$cpus" ./build/bench --impl "$impl:A1,$impl:A2" --design abba --blocks 2 \
            --batch "$k" --sizes "$ord" --threads "$t" --session "aa-$tag" \
            --raw "$G/aa-$tag-raw.csv" --csv "$G/aa-$tag.csv" --meta "$G/aa-$tag-meta-$s.json" \
            > "$G/aa-$tag-$s.txt" 2>&1 || { log "A/A $tag process $s rc=$?"; rc=1; }
    done
    python3 -B scripts/tier2_ci.py "$G/aa-$tag-raw.csv" --meta "$G"/aa-$tag-meta-*.json \
        --base A1 --new A2 --threshold 0.005 --confidence 0.95 --csv "$G/aa-$tag-ci.csv" \
        | tee "$G/aa-$tag-ci.txt"
    return $(( rc || PIPESTATUS[0] ))
}
if [[ -z $ONLY || $ONLY == aa ]]; then
    step "aa calibrate 1T" aa_cal  1T 2 1 "$SZ1" avx2_unroll,avx2_prefetch
    step "aa 1T"           aa_zero 1T 2 1 "$SZ1" avx2_unroll
    step "aa calibrate 8T" aa_cal  8T 0-7 8 "$SZ8" openblas:A1,openblas:A2
    step "aa 8T"           aa_zero 8T 0-7 8 "$SZ8" openblas
fi

# ---- A/A list-order test (ONLY=aa-order) -------------------------------------------------
# 2026-12-05: three A/A runs at 8T leaned the same way (A2, listed second, about 0.08 % slower at
# N=1024). One session alternates the list order per process: A1,A2 in odd processes, A2,A1 in
# even ones (the size order alternates per pair). A list-position effect gives the two groups
# opposite signs; aa_order_report.py separates it from a label effect. Result: neither.
aa_order() {
    local tag=$1 cpus=$2 t=$3 sizes=$4 impl=$5 k s grp list ord rc=0
    k=$(cat "$G/aa-ktable-$tag.txt") || return 1
    local rev; rev=$(tr , '\n' <<< "$sizes" | tac | paste -sd, -)
    for ((s = 1; s <= 2 * R_ORDER; ++s)); do
        if (( s % 2 )); then grp=fwd; list="$impl:A1,$impl:A2"; else grp=swap; list="$impl:A2,$impl:A1"; fi
        ord=$sizes; (( (s + 1) / 2 % 2 == 0 )) && ord=$rev
        taskset -c "$cpus" ./build/bench --impl "$list" --design abba --blocks 2 \
            --batch "$k" --sizes "$ord" --threads "$t" --session "aa-order-$tag-$grp" \
            --raw "$G/aa-order-$tag-$grp-raw.csv" --csv "$G/aa-order-$tag-$grp.csv" \
            --meta "$G/aa-order-$tag-$grp-meta-$s.json" > "$G/aa-order-$tag-$s.txt" 2>&1 ||
            { log "aa-order $tag process $s rc=$?"; rc=1; }
    done
    for grp in fwd swap; do
        python3 -B scripts/tier2_ci.py "$G/aa-order-$tag-$grp-raw.csv" \
            --meta "$G"/aa-order-$tag-$grp-meta-*.json --base A1 --new A2 --threshold 0.005 \
            --confidence 0.95 --csv "$G/aa-order-$tag-$grp-ci.csv" > "$G/aa-order-$tag-$grp-ci.txt" || rc=1
    done
    python3 -B "$H/aa_order_report.py" "$G/aa-order-$tag-fwd-ci.csv" "$G/aa-order-$tag-swap-ci.csv" \
        | tee "$G/aa-order-$tag-report.txt"
    return $(( rc || PIPESTATUS[0] ))
}
if [[ $ONLY == aa-order ]]; then
    step "aa-order calibrate 8T" aa_cal   8T 0-7 8 "$SZ8" openblas:A1,openblas:A2
    step "aa-order 8T"           aa_order 8T 0-7 8 "$SZ8" openblas
fi

# ---- end -----------------------------------------------------------------------------
snapshot end
if [[ -z $ONLY || $ONLY == aa ]]; then
    log "verdicts (the A/A zero check passes when every size is 'equivalent' at threshold 0.5%):"
    grep -h "verdict" "$G"/aa-1T-ci.txt "$G"/aa-8T-ci.txt 2>/dev/null
fi
if (( ${#failed[@]} )); then log "FAILED steps: ${failed[*]}"; else log "all steps rc=0"; fi
log "done; results in $G (frequency still locked: sudo ./scripts/restore_env.sh when finished)"
