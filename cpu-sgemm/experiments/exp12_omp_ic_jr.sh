#!/usr/bin/env bash
# Experiment 12: 2D (ic, jr) scheduling vs 1D `ic` (v11 omp_shared_b vs v12 omp_ic_jr).
# Uses dense small/medium matrix sizes to highlight concurrency gains when M <= T * MC.
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/preflight.sh
measurement_preflight exp12  # §4.1 conditions; FORCE=1 for an informal run
SIZES=${SIZES:-64,96,128,192,256,384,512,1024,2048}
CCD0_CPUS=${CCD0_CPUS:-0-7}
ALL_CPUS=${ALL_CPUS:-0-15}

export OMP_DYNAMIC=false
export OMP_PLACES=cores
export OMP_PROC_BIND=close

out_dir="results/$(hostname)/exp12_omp_ic_jr"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

taskset -c "$CCD0_CPUS" ./build/verify --impl omp_shared_b,omp_ic_jr --threads 8
taskset -c "$ALL_CPUS" ./build/verify --impl omp_shared_b,omp_ic_jr --threads 16

taskset -c "$CCD0_CPUS" ./build/bench --impl omp_shared_b,omp_ic_jr \
    --sizes "$SIZES" --threads 8 --csv "$csv"
taskset -c "$ALL_CPUS" ./build/bench --impl omp_shared_b,omp_ic_jr \
    --sizes "$SIZES" --threads 16 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
