#!/usr/bin/env bash
# Experiment 09: C intrinsics vs hand-written System V AVX-512 assembly (v8 vs v9 vs 1T openblas).
# Runs interleaved forward/reverse rounds to eliminate ordering bias on single-core throughput.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
ROUNDS=${ROUNDS:-4}

out_dir="results/$(hostname)/exp09_avx512_asm"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx512_params_tuned,avx512_asm,openblas --threads 1

for ((r = 1; r <= ROUNDS; ++r)); do
    if (( r % 2 == 1 )); then
        order="avx512_params_tuned,avx512_asm,openblas"
    else
        order="openblas,avx512_asm,avx512_params_tuned"
    fi
    taskset -c "$CORE" ./build/bench --impl "$order" --sizes "$SIZES" \
        --threads 1 --csv "$csv"
done

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
