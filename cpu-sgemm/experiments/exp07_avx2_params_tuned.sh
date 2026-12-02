#!/usr/bin/env bash
# Experiment 07: Joint 5-parameter tuning for AVX2 (v6 avx2_prefetch vs v7 avx2_params_tuned vs openblas).
# Set RUN_SEARCH=1 to run coarse screening over candidate (MR, NR, MC, NC, KC) tuples.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
RUN_SEARCH=${RUN_SEARCH:-0}

out_dir="results/$(hostname)/exp07_avx2_params_tuned"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
search_csv="$out_dir/$stamp-search.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp07_search_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_prefetch,avx2_params_tuned,openblas --threads 1

if [[ "$RUN_SEARCH" == "1" ]]; then
    # Candidate (MR:NR:MC:NC:KC) tuples within Zen 4 L1d/L2/L3 bounds.
    candidates=(
        "8:8:128:512:256"
        "12:8:144:512:256"
        "4:16:128:480:256"
        "6:16:144:480:256"
        "6:16:192:480:192"
        "6:16:120:480:384"
    )
    for tuple in "${candidates[@]}"; do
        IFS=':' read -r mr nr mc nc kc <<< "$tuple"
        rm -rf "$tmp_build"
        flags="-DSGEMM_V7_MR=$mr -DSGEMM_V7_NR=$nr -DSGEMM_V7_MC=$mc -DSGEMM_V7_NC=$nc -DSGEMM_V7_KC=$kc"
        cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags"
        cmake --build "$tmp_build" -j
        taskset -c "$CORE" "$tmp_build/verify" --impl avx2_params_tuned --sizes 63,64,65,257 --threads 1
        taskset -c "$CORE" "$tmp_build/bench" --impl avx2_params_tuned --sizes 256,512,1024,2048 \
            --warmup 3 --reps 10 --threads 1 --csv "$search_csv"
    done
    python3 scripts/plot.py "$search_csv" -o "$out_dir/$stamp-search.svg"
fi

taskset -c "$CORE" ./build/bench --impl avx2_prefetch,avx2_params_tuned,openblas \
    --sizes "$SIZES" --threads 1 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
