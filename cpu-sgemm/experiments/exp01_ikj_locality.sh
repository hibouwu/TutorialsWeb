#!/usr/bin/env bash
# Experiment 01: Loop reordering (v0 naive vs v1 ikj), plus a scalar non-vectorized
# ikj control build (-fno-tree-vectorize -fno-slp-vectorize) and optional perf stat.
# Set RUN_PERF=1 to collect L1d / L2 / dTLB hardware counters at N=1024.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,512,1024,2048}
MAX_SECONDS=${MAX_SECONDS:-30}
RUN_PERF=${RUN_PERF:-0}

out_dir="results/$(hostname)/exp01_ikj_locality"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
csv_novec="$out_dir/$stamp-novec.csv"
svg="$out_dir/$stamp.svg"
novec_build="/tmp/cpu_sgemm_exp01_novec_$$"
trap 'rm -rf "$novec_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl naive,ikj --threads 1

taskset -c "$CORE" ./build/bench --impl naive --sizes "$SIZES" \
    --threads 1 --max-seconds "$MAX_SECONDS" --csv "$csv"
taskset -c "$CORE" ./build/bench --impl ikj --sizes "$SIZES" \
    --threads 1 --csv "$csv"

# Isolated scalar control: same restrict contract, compiler auto-vectorization disabled.
cmake -S . -B "$novec_build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_FLAGS="-fno-tree-vectorize -fno-slp-vectorize"
cmake --build "$novec_build" -j
taskset -c "$CORE" "$novec_build/bench" --impl ikj --sizes "$SIZES" \
    --threads 1 --csv "$csv_novec"

if [[ "$RUN_PERF" == "1" ]]; then
    events="cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,l2_cache_accesses_from_l1_dc_misses,l2_cache_misses_from_l1_dc_miss,dTLB-loads,dTLB-load-misses"
    for impl in naive ikj; do
        taskset -c "$CORE" perf stat -e "$events" \
            ./build/bench --impl "$impl" --sizes 1024 --warmup 2 --reps 5 --threads 1 \
            2>&1 | tee "$out_dir/$stamp-perf-$impl.log"
    done
fi

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV (native): $csv"
echo "CSV (no-vec): $csv_novec"
echo "SVG: $svg"
