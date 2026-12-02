#!/usr/bin/env bash
# Experiment 05: 4x K-loop unrolling (v4 avx2_gotoblas_pack vs v5 avx2_unroll).
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,512,1024,2048}

out_dir="results/$(hostname)/exp05_k_unroll"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_gotoblas_pack,avx2_unroll --threads 1

taskset -c "$CORE" ./build/bench --impl avx2_gotoblas_pack,avx2_unroll --sizes "$SIZES" \
    --threads 1 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
