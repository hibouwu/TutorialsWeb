#!/usr/bin/env bash
# Experiment 11: Cooperative shared packed_B vs private packed_B (v10 omp_ic vs v11 omp_shared_b).
# Tests 8T single-CCD (0-7) and 16T dual-CCD (0-15), with optional amd_l3 perf stat (RUN_PERF=1).
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/preflight.sh
measurement_preflight exp11  # §4.1 conditions; FORCE=1 for an informal run
SIZES=${SIZES:-64,128,256,512,1024,2048}
CCD0_CPUS=${CCD0_CPUS:-0-7}
ALL_CPUS=${ALL_CPUS:-0-15}
RUN_PERF=${RUN_PERF:-0}

export OMP_DYNAMIC=false
export OMP_PLACES=cores
export OMP_PROC_BIND=close

out_dir="results/$(hostname)/exp11_omp_shared_b"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

taskset -c "$CCD0_CPUS" ./build/verify --impl omp_ic,omp_shared_b --threads 8
taskset -c "$ALL_CPUS" ./build/verify --impl omp_ic,omp_shared_b --threads 16

taskset -c "$CCD0_CPUS" ./build/bench --impl omp_ic,omp_shared_b \
    --sizes "$SIZES" --threads 8 --csv "$csv"
taskset -c "$ALL_CPUS" ./build/bench --impl omp_ic,omp_shared_b \
    --sizes "$SIZES" --threads 16 --csv "$csv"

if [[ "$RUN_PERF" == "1" ]]; then
    l3_events="amd_l3/l3_lookup_state.all_coherent_accesses_to_l3/,amd_l3/l3_lookup_state.l3_hit/,amd_l3/l3_lookup_state.l3_miss/"
    for impl in omp_ic omp_shared_b; do
        taskset -c "$CCD0_CPUS" perf stat -e "$l3_events" \
            ./build/bench --impl "$impl" --sizes 2048 --warmup 2 --reps 10 --threads 8 \
            2>&1 | tee "$out_dir/$stamp-perf-8t-$impl.log"
    done
fi

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
