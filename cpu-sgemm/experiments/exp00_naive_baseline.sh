#!/usr/bin/env bash
# Experiment 00: Single-core baseline (v0 naive vs 1T OpenBLAS).
# Outputs CSV and SVG to results/<hostname>/exp00_naive_baseline/.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,512,1024,2048}
MAX_SECONDS=${MAX_SECONDS:-30}

out_dir="results/$(hostname)/exp00_naive_baseline"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl naive,openblas --threads 1

taskset -c "$CORE" ./build/bench --impl naive --sizes "$SIZES" \
    --threads 1 --max-seconds "$MAX_SECONDS" --csv "$csv"
taskset -c "$CORE" ./build/bench --impl openblas --sizes "$SIZES" \
    --threads 1 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
