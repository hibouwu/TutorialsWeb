#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/cpu_env.sh"

lock_environment
read_policies
if [[ -e $snapshot ]]; then
    echo "Restore the existing snapshot first: $snapshot" >&2
    exit 1
fi
# cpupower accepts frequencies such as 4000MHz or 4GHz.
command -v cpupower >/dev/null || { echo 'cpupower is required' >&2; exit 1; }
freq=${FREQ:-4000MHz}
tmp=$(mktemp "${snapshot}.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
snapshot_policies=("${policies[@]}")
if [[ -f $boost ]]; then
    value=$(<"$boost")
    printf 'boost %s\n' "$value" >> "$tmp"
    # The global boost switch can update limits and boost flags outside CPUS.
    if [[ $value != 0 ]]; then snapshot_policies=("$cpu_root"/cpufreq/policy[0-9]*); fi
fi
for policy in "${snapshot_policies[@]}"; do
    governor=$(<"$policy/scaling_governor")
    minimum=$(<"$policy/scaling_min_freq")
    maximum=$(<"$policy/scaling_max_freq")
    policy_boost=-
    if [[ -f $policy/boost ]]; then policy_boost=$(<"$policy/boost"); fi
    printf '%s %s %s %s %s\n' "$policy" "$governor" "$minimum" "$maximum" "$policy_boost" >> "$tmp"
done
mv -- "$tmp" "$snapshot"
echo "Saved CPU settings to $snapshot"

if [[ -f $boost && $value != 0 ]]; then echo 0 > "$boost"; fi
cpupower -c "$cpus" frequency-set -g performance
cpupower -c "$cpus" frequency-set -u "$freq" -d "$freq"
sync
echo 3 > /proc/sys/vm/drop_caches
for policy in "${policies[@]}"; do
    if [[ -r $policy/scaling_cur_freq ]]; then
        echo "${policy##*/} current frequency (kHz): $(<"$policy/scaling_cur_freq")"
    fi
done
