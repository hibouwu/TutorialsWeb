#!/usr/bin/env bash
# Experiment 13: Multi-thread 5-parameter tuning & CCD topology comparison
# (v12 omp_ic_jr vs v13 omp_ccd vs MT openblas).
# Compares 8+0 single-CCD (0-7), 4+4 cross-CCD (0-3,8-11), and 8+8 dual-CCD (0-15).
# Set RUN_SEARCH=1 to run 5-parameter screening on v13 before final comparison.
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/preflight.sh
measurement_preflight exp13  # §4.1 conditions; FORCE=1 for an informal run
SIZES=${SIZES:-64,128,256,511,512,513,1023,1024,1025,2048}
CCD_8_0=${CCD_8_0:-0-7}
CCD_4_4=${CCD_4_4:-0-3,8-11}
CCD_8_8=${CCD_8_8:-0-15}
RUN_SEARCH=${RUN_SEARCH:-0}

export OMP_DYNAMIC=false
export OMP_PLACES=cores
export OMP_PROC_BIND=close

out_dir="results/$(hostname)/exp13_omp_ccd_and_tuned"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
csv="$out_dir/$stamp.csv"
search_csv="$out_dir/$stamp-search.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp13_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS= \
    -DSGEMM_TUNE_SRC= -DSGEMM_TUNE_DEFS= -DSGEMM_ENABLE_V13_ASM_CTRL=OFF
cmake --build build -j

taskset -c "$CCD_8_0" ./build/verify --impl omp_ic_jr,omp_ccd,openblas --threads 8
taskset -c "$CCD_4_4" ./build/verify --impl omp_ic_jr,omp_ccd,openblas --threads 8
taskset -c "$CCD_8_8" ./build/verify --impl omp_ic_jr,omp_ccd,openblas --threads 16

if [[ "$RUN_SEARCH" == "1" ]]; then
    candidates=(
        "8:32:64:512:256"
        "8:32:96:512:384"
        "8:32:128:512:256"
        "12:32:96:480:192"
        "12:32:144:480:160"
    )
    for tuple in "${candidates[@]}"; do
        IFS=':' read -r mr nr mc nc kc <<< "$tuple"
        rm -rf "$tmp_build"
        flags="-DSGEMM_V13_MR=$mr -DSGEMM_V13_NR=$nr -DSGEMM_V13_MC=$mc -DSGEMM_V13_NC=$nc -DSGEMM_V13_KC=$kc"
        cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags"
        cmake --build "$tmp_build" -j
        taskset -c "$CCD_8_8" "$tmp_build/verify" --impl omp_ccd --sizes 63,64,65,257 --threads 16
        taskset -c "$CCD_8_0" "$tmp_build/bench" --impl omp_ccd \
            --sizes 256,512,1024,2048 --warmup 3 --reps 10 --threads 8 --csv "$search_csv"
        taskset -c "$CCD_8_8" "$tmp_build/bench" --impl omp_ccd \
            --sizes 256,512,1024,2048 --warmup 3 --reps 10 --threads 16 --csv "$search_csv"
    done
    python3 scripts/plot.py "$search_csv" -o "$out_dir/$stamp-search.svg"
fi

# 8+0 (single CCD, 8T) vs 4+4 (cross CCD, 8T) vs 8+8 (all 16 physical cores, 16T).
taskset -c "$CCD_8_0" ./build/bench --impl omp_ic_jr,omp_ccd,openblas \
    --sizes "$SIZES" --threads 8 --csv "$csv"
taskset -c "$CCD_4_4" ./build/bench --impl omp_ic_jr,omp_ccd,openblas \
    --sizes "$SIZES" --threads 8 --csv "$csv"
taskset -c "$CCD_8_8" ./build/bench --impl omp_ic_jr,omp_ccd,openblas \
    --sizes "$SIZES" --threads 16 --csv "$csv"

python3 scripts/plot.py "$csv" -o "$svg"
echo "CSV: $csv"
echo "SVG: $svg"
