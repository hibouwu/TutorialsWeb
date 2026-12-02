# Shared by the three Linux environment scripts (Bash).
cpu_root=/sys/devices/system/cpu
boost=$cpu_root/cpufreq/boost
snapshot=/run/cpu-sgemm-env.snapshot

read_cpu_list() {
    cpus=${CPUS:-${CORE:-2}}
    local item first last cpu
    local -a ranges
    cpu_ids=()
    if [[ ! $cpus =~ ^[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*$ ]]; then
        echo "Invalid CPU list: $cpus" >&2
        return 1
    fi
    IFS=, read -ra ranges <<< "$cpus"
    for item in "${ranges[@]}"; do
        first=$((10#${item%-*}))
        last=$((10#${item##*-}))
        if (( first > last )) || [[ ! -d $cpu_root/cpu$last ]]; then
            echo "Invalid CPU range: $item" >&2
            return 1
        fi
        for ((cpu=first; cpu<=last; ++cpu)); do
            [[ -d $cpu_root/cpu$cpu ]] || { echo "Missing CPU $cpu" >&2; return 1; }
            cpu_ids+=("$cpu")
        done
    done
}

read_policies() {
    read_cpu_list
    local cpu policy
    local -A seen=()
    policies=()
    for cpu in "${cpu_ids[@]}"; do
        policy=$(realpath -e "$cpu_root/cpu$cpu/cpufreq")
        if [[ ! ${seen[$policy]+yes} ]]; then
            policies+=("$policy")
            seen[$policy]=1
        fi
    done
}

# Raise the ceiling first only if the new floor exceeds the current ceiling.
set_limits() {
    local policy=$1 minimum=$2 maximum=$3
    if (( minimum > $(<"$policy/scaling_max_freq") )); then
        echo "$maximum" > "$policy/scaling_max_freq"
        echo "$minimum" > "$policy/scaling_min_freq"
    else
        echo "$minimum" > "$policy/scaling_min_freq"
        echo "$maximum" > "$policy/scaling_max_freq"
    fi
}

lock_environment() {
    exec 9>/run/cpu-sgemm-env.lock
    flock -x 9
}
