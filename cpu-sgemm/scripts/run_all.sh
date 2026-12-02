#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/cpu_env.sh
read_cpu_list
for cpu in "${cpu_ids[@]}"; do
    policy=$cpu_root/cpu$cpu/cpufreq/scaling_governor
    governor=unknown
    if [[ -r $policy ]]; then governor=$(<"$policy"); fi
    if [[ $governor != performance ]]; then
        echo "警告：CPU $cpu 当前 governor 为 $governor，建议正式测量时使用 performance。" >&2
    fi
done
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
verify_threads=1
args=("$@")
for ((i=0; i<${#args[@]}; ++i)); do
    if [[ ${args[i]} == --threads ]]; then verify_threads=${args[i+1]:?missing thread count}; fi
done
taskset -c "$cpus" ./build/verify --impl all --threads "$verify_threads"

dir="results/$(hostname)"
mkdir -p "$dir"
csv="$dir/$(date +%Y%m%d-%H%M%S).csv"
echo "CSV: $csv"
taskset -c "$cpus" ./build/bench --impl all "$@" --csv "$csv"
