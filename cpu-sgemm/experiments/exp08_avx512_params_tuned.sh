#!/usr/bin/env bash
# Experiment 08: AVX-512 upgrade + 5-parameter tuning (v7 avx2_params_tuned vs v8 avx512_params_tuned vs openblas).
# Includes an optional controlled YMM vs ZMM comparison at identical 6x16 shape (RUN_SEARCH=1)
# and candidate screening over (MR, NR, MC, NC, KC) for 32 ZMM registers.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
RUN_SEARCH=${RUN_SEARCH:-0}

out_dir="results/$(hostname)/exp08_avx512_params_tuned"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
isa_csv="$out_dir/$stamp-same-shape-6x16.csv"
search_csv="$out_dir/$stamp-search.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp08_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_params_tuned,avx512_params_tuned,openblas --threads 1

if [[ "$RUN_SEARCH" == "1" ]]; then
    # 1) Controlled ISA comparison at identical 6x16 / 144x480x256 and matching fence.
    rm -rf "$tmp_build"
    cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_FLAGS="-DSGEMM_V8_MR=6 -DSGEMM_V8_NR=16 -DSGEMM_V8_MC=144 -DSGEMM_V8_NC=480 -DSGEMM_V8_KC=256"
    cmake --build "$tmp_build" -j
    taskset -c "$CORE" "$tmp_build/bench" --impl avx2_params_tuned,avx512_params_tuned \
        --sizes 256,257,512,513,1024 --warmup 3 --reps 10 --threads 1 --csv "$isa_csv"

    # 2) Candidate AVX-512 5-parameter tuples (nr=16 and nr=32 lines).
    candidates=(
        "8:16:144:480:256"
        "14:16:140:480:256"
        "16:16:128:480:256"
        "8:32:128:512:192"
        "12:32:144:480:160"
        "12:32:144:512:128"
    )
    for tuple in "${candidates[@]}"; do
        IFS=':' read -r mr nr mc nc kc <<< "$tuple"
        rm -rf "$tmp_build"
        flags="-DSGEMM_V8_MR=$mr -DSGEMM_V8_NR=$nr -DSGEMM_V8_MC=$mc -DSGEMM_V8_NC=$nc -DSGEMM_V8_KC=$kc"
        cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags"
        cmake --build "$tmp_build" -j
        taskset -c "$CORE" "$tmp_build/verify" --impl avx512_params_tuned --sizes 63,64,65,257 --threads 1
        taskset -c "$CORE" "$tmp_build/bench" --impl avx512_params_tuned --sizes 256,512,1024,2048 \
            --warmup 3 --reps 10 --threads 1 --csv "$search_csv"
    done
    python3 scripts/plot.py "$search_csv" -o "$out_dir/$stamp-search.svg"
fi

taskset -c "$CORE" ./build/bench --impl avx2_params_tuned,avx512_params_tuned,openblas \
    --sizes "$SIZES" --threads 1 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
