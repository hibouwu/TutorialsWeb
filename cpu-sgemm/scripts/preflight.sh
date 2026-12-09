# Measurement preflight shared by the experiment scripts (sourced; Bash).
# Checks the conditions of docs/METHODOLOGY.md §4.1: every cpufreq policy locked at the base
# frequency with boost off, AC power with the battery not charging, WiFi off, and no IDE or
# agent processes. Refuses unless FORCE=1; a forced run is not a formal result, and sets
# PREFLIGHT_FAILED=1 so callers can mark it (search.sh then does not lock parameters).
#   measurement_preflight NAME
PREFLIGHT_FAILED=0
measurement_preflight() {
    local name=$1 khz=${BASE_KHZ:-2401000} root=/sys/devices/system/cpu/cpufreq p s proc
    local -a bad=()
    [[ $(cat "$root/boost" 2>/dev/null) == 0 ]] || bad+=("boost is not off")
    for p in "$root"/policy*; do
        if [[ $(<"$p/scaling_governor") != performance || $(<"$p/scaling_min_freq") != "$khz" ||
              $(<"$p/scaling_max_freq") != "$khz" ]]; then
            bad+=("${p##*/} is not locked at $khz kHz (sudo env CPUS=0-31 FREQ=2401MHz ./scripts/setup_env.sh)")
            break
        fi
    done
    local ac=none charging=0
    for s in /sys/class/power_supply/*; do
        case $(cat "$s/type" 2>/dev/null) in
            Mains) [[ $ac == 1 ]] || ac=$(cat "$s/online" 2>/dev/null) ;;
            Battery) [[ $(cat "$s/status" 2>/dev/null) != Charging ]] || charging=1 ;;
        esac
    done
    [[ $ac == 1 ]] || bad+=("AC power is not online")
    (( charging == 0 )) || bad+=("the battery is charging; wait until it is full")
    # The WiFi driver (rtw89) kept a kernel worker at 35-65 % of one CPU, the one irqbalance gave
    # its interrupt; configurations containing that CPU or its SMT sibling lost time (frequency stability test).
    if ! command -v nmcli >/dev/null; then
        bad+=("nmcli is missing; cannot verify WiFi radio state")
    else
        local wifi_state
        if ! wifi_state=$(LC_ALL=C nmcli -t -f WIFI radio 2>/dev/null); then
            bad+=("cannot query WiFi radio status via nmcli")
        elif [[ $wifi_state == enabled ]]; then
            bad+=("WiFi is on (run through scripts/measure.sh, which turns it off and back on)")
        fi
    fi
    for proc in code code-oss cursor antigravity agy claude codex; do
        if pgrep -x "$proc" >/dev/null; then bad+=("$proc is running (close it first)"); fi
    done
    (( ${#bad[@]} )) || return 0
    for s in "${bad[@]}"; do echo "$name: preflight: $s" >&2; done
    if [[ ${FORCE:-0} == 1 ]]; then
        PREFLIGHT_FAILED=1
        echo "$name: FORCE=1: continuing; this is not a formal result" >&2
    else
        echo "$name: fix the above, or set FORCE=1 for an informal run" >&2
        exit 1
    fi
}
