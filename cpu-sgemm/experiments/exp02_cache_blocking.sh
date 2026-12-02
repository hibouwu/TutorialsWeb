#!/usr/bin/env bash
# Experiment 02: Cache blocking (v1 ikj vs v2 blocked), including non-power-of-two
# sizes and a sweep over SGEMM_BS candidates (separated by `params` in CSV/plot).
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
BS_LIST=${BS_LIST:-32,64,128}

out_dir="results/$(hostname)/exp02_cache_blocking"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp02_bs_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl ikj,blocked --threads 1

taskset -c "$CORE" ./build/bench --impl ikj --sizes "$SIZES" --threads 1 --csv "$csv"

IFS=',' read -ra bs_values <<< "$BS_LIST"
for bs in "${bs_values[@]}"; do
    rm -rf "$tmp_build"
    cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="-DSGEMM_BS=$bs"
    cmake --build "$tmp_build" -j
    taskset -c "$CORE" "$tmp_build/verify" --impl blocked --sizes 63,64,65,257 --threads 1
    taskset -c "$CORE" "$tmp_build/bench" --impl blocked --sizes "$SIZES" --threads 1 --csv "$csv"
done

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
