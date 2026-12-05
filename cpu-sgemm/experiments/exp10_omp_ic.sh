#!/usr/bin/env bash
# Experiment 10: OpenMP `ic` parallelization with private A/B (v8 1T vs v10 omp_ic at 1T/8T/16T).
# Runs single-core, single-CCD 8T (0-7), and dual-CCD 16T (0-15) into one CSV for scaling plots.
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/preflight.sh
measurement_preflight exp10  # §4.1 conditions; FORCE=1 for an informal run
SIZES=${SIZES:-64,128,256,512,1024,2048}
SINGLE_CORE=${SINGLE_CORE:-2}
CCD0_CPUS=${CCD0_CPUS:-0-7}
ALL_CPUS=${ALL_CPUS:-0-15}

export OMP_DYNAMIC=false
export OMP_PLACES=cores
export OMP_PROC_BIND=close

out_dir="results/$(hostname)/exp10_omp_ic"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

taskset -c "$SINGLE_CORE" ./build/verify --impl avx512_params_tuned,omp_ic --threads 1
taskset -c "$CCD0_CPUS" ./build/verify --impl omp_ic --threads 8
taskset -c "$ALL_CPUS" ./build/verify --impl omp_ic --threads 16

taskset -c "$SINGLE_CORE" ./build/bench --impl avx512_params_tuned,omp_ic \
    --sizes "$SIZES" --threads 1 --csv "$csv"
taskset -c "$CCD0_CPUS" ./build/bench --impl omp_ic \
    --sizes "$SIZES" --threads 8 --csv "$csv"
taskset -c "$ALL_CPUS" ./build/bench --impl omp_ic \
    --sizes "$SIZES" --threads 16 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
