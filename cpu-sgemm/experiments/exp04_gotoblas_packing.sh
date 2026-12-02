#!/usr/bin/env bash
# Experiment 04: GotoBLAS 5-loop + micro-panel packing (v3 avx2_8x8 vs v4 avx2_gotoblas_pack).
# Includes adjacent non-power-of-two sizes (511/512/513, 1023/1024/1025) to observe
# cache set conflict elimination, plus optional perf stat (RUN_PERF=1) at N=1024.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
RUN_PERF=${RUN_PERF:-0}

out_dir="results/$(hostname)/exp04_gotoblas_packing"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_8x8,avx2_gotoblas_pack --threads 1

taskset -c "$CORE" ./build/bench --impl avx2_8x8,avx2_gotoblas_pack --sizes "$SIZES" \
    --threads 1 --csv "$csv"

if [[ "$RUN_PERF" == "1" ]]; then
    events="cycles,instructions,L1-dcache-loads,L1-dcache-load-misses,l2_cache_accesses_from_l1_dc_misses,l2_cache_misses_from_l1_dc_miss,dTLB-loads,dTLB-load-misses"
    for impl in avx2_8x8 avx2_gotoblas_pack; do
        taskset -c "$CORE" perf stat -e "$events" \
            ./build/bench --impl "$impl" --sizes 1024 --warmup 2 --reps 10 --threads 1 \
            2>&1 | tee "$out_dir/$stamp-perf-$impl.log"
    done
fi

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
