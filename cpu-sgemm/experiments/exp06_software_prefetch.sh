#!/usr/bin/env bash
# Experiment 06: Software prefetch ablation (v5 avx2_unroll vs v6 avx2_prefetch).
# Tests individual prefetch streams (off, A-only, B-only, A+B, A+B+C) across
# interleaved rounds to measure small paired differences reliably on Zen 4.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-256,512,1024,2048}
ROUNDS=${ROUNDS:-3}

out_dir="results/$(hostname)/exp06_software_prefetch"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)
summary_csv="$out_dir/$stamp-ablation.csv"
main_csv="$out_dir/$stamp.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp06_pf_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_unroll,avx2_prefetch --threads 1

# Paired interleaved comparison between default v5 and v6.
for ((r = 1; r <= ROUNDS; ++r)); do
    if (( r % 2 == 1 )); then
        order="avx2_unroll,avx2_prefetch"
    else
        order="avx2_prefetch,avx2_unroll"
    fi
    taskset -c "$CORE" ./build/bench --impl "$order" --sizes "$SIZES" \
        --threads 1 --csv "$main_csv"
done

# Single-stream toggles (A_LINES, B_LINES, PACK_A, PACK_B, PREFETCH_C).
configs=(
    "off:0:0:0:0:0"
    "a_only:2:0:1:0:0"
    "b_only:0:2:0:1:0"
    "ab_default:2:2:1:1:0"
    "abc_on:2:2:1:1:1"
)
echo "tag,impl,N,mean_s,gflops" > "$summary_csv"
for entry in "${configs[@]}"; do
    IFS=':' read -r tag al bl pa pb pc <<< "$entry"
    rm -rf "$tmp_build"
    flags="-DSGEMM_PREFETCH_A_LINES=$al -DSGEMM_PREFETCH_B_LINES=$bl"
    flags="$flags -DSGEMM_PACK_A_LINES=$pa -DSGEMM_PACK_B_ROWS=$pb -DSGEMM_PREFETCH_C=$pc"
    cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags"
    cmake --build "$tmp_build" -j
    raw_csv="$out_dir/$stamp-$tag.csv"
    taskset -c "$CORE" "$tmp_build/bench" --impl avx2_prefetch --sizes "$SIZES" \
        --threads 1 --csv "$raw_csv"
    awk -F',' -v t="$tag" 'NR>1 { printf "%s,%s,%s,%s,%s\n", t, $1, $2, $9, $12 }' "$raw_csv" >> "$summary_csv"
done

python3 scripts/plot.py "$main_csv" -o "$svg"
echo "Paired CSV: $main_csv"
echo "Ablation summary: $summary_csv"
echo "SVG: $svg"
