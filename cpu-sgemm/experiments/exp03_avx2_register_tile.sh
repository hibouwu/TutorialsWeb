#!/usr/bin/env bash
# Experiment 03: Register blocking without packing (v2 blocked vs v3 avx2_8x8).
# Quantifies holding an 8x8 tile of C in YMM registers with explicit FMA.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,512,1024,2048}

out_dir="results/$(hostname)/exp03_avx2_register_tile"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl blocked,avx2_8x8 --threads 1

taskset -c "$CORE" ./build/bench --impl blocked,avx2_8x8 --sizes "$SIZES" \
    --threads 1 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
