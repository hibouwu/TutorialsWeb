#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/cpu_env.sh"

lock_environment
if [[ -e $snapshot ]]; then
    # Boost and governor changes can affect the allowed frequency range.
    while read -r entry value rest; do
        if [[ $entry == boost && $(<"$boost") != "$value" ]]; then echo "$value" > "$boost"; fi
    done < "$snapshot"
    while read -r policy governor minimum maximum policy_boost; do
        [[ $policy == boost ]] && continue
        if [[ $policy_boost != - && $(<"$policy/boost") != "$policy_boost" ]]; then
            echo "$policy_boost" > "$policy/boost"
        fi
        if [[ $(<"$policy/scaling_governor") != "$governor" ]]; then
            echo "$governor" > "$policy/scaling_governor"
        fi
        if [[ $(<"$policy/scaling_min_freq") != "$minimum" ||
              $(<"$policy/scaling_max_freq") != "$maximum" ]]; then
            set_limits "$policy" "$minimum" "$maximum"
        fi
    done < "$snapshot"
    while read -r policy governor minimum maximum policy_boost; do
        if [[ $policy == boost ]]; then
            [[ $(<"$boost") == "$governor" ]]
        else
            [[ ( $policy_boost == - || $(<"$policy/boost") == "$policy_boost" ) &&
               $(<"$policy/scaling_governor") == "$governor" &&
               $(<"$policy/scaling_min_freq") == "$minimum" &&
               $(<"$policy/scaling_max_freq") == "$maximum" ]]
        fi || { echo "Restore readback failed for $policy; snapshot retained" >&2; exit 1; }
    done < "$snapshot"
    rm -- "$snapshot"
else
    read_policies
    echo "No snapshot, restoring fallback settings on CPUs $cpus" >&2
    if [[ -f $boost ]]; then echo 1 > "$boost"; fi
    cpupower -c "$cpus" frequency-set -d 800MHz -u 5500MHz
    cpupower -c "$cpus" frequency-set -g powersave
fi
