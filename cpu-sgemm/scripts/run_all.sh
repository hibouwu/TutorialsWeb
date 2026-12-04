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
# bench refuses any placement but pinned_1to1 (one logical CPU per thread, distinct
# cores): bind OpenMP threads to cores, and give a CPU list without SMT siblings
# (e.g. CPUS=0-7, not 0-7,16-23). Caller-set values are kept.
export OMP_DYNAMIC=${OMP_DYNAMIC:-false}
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_PROC_BIND=${OMP_PROC_BIND:-close}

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
stamp=$(date +%Y%m%d-%H%M%S)
csv="$dir/$stamp.csv"
raw="$dir/$stamp-raw.csv"
meta="$dir/$stamp-meta.json"
# Tier 1 overview: every implementation in one process (rounds design, one K per
# candidate). Serial and pooled candidates share the process, so bench warns about
# spinning pool workers; formal comparisons use the experiments/ scripts instead.
taskset -c "$cpus" ./build/bench --impl all "$@" --raw "$raw" --csv "$csv" --meta "$meta"
echo "Summary CSV: $csv"
echo "Raw CSV: $raw"
echo "Meta JSON: $meta"
