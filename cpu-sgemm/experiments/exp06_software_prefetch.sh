#!/usr/bin/env bash
# Experiment 06: Software prefetch (v5 avx2_unroll vs v6 avx2_prefetch).
# Main comparison: Tier 2 paired ABBA/BAAB blocks (docs/METHODOLOGY.md §5.1) in SESSIONS
# independent processes. scripts/tier2_ci.py averages the blocks of each process and
# builds the confidence interval over processes, the unit of inference (§5.3); more
# processes, not more blocks per process, narrow it. DIAG=1 adds a pure-wall K=1 stream
# for the distribution diagnosis of §5.2 (one process: it cannot show between-process
# modes; those show up in tier2_ci.py's per-process gains).
# Ablation: single-stream toggles of the individual prefetch streams (off, A-only,
# B-only, A+B, A+B+C). Each toggle is a separate binary, so it cannot be paired in one
# process; read the ablation as a contour, not as a significance test.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-256,512,1024,2048}
SESSIONS=${SESSIONS:-12}  # independent processes = inference units; Gate 2 fixes the formal count
BLOCKS=${BLOCKS:-2}       # ABBA/BAAB blocks per process (averaged inside the process)
BATCH=${BATCH:-auto}      # formal: the frozen N:K table from Gate 2; auto: session 1 calibrates, the rest reuse its K
CONFIDENCE=${CONFIDENCE:-0.95}
THRESHOLD=${THRESHOLD:-0.01}
DIAG=${DIAG:-1}           # 1: also record a PMU-off K=1 stream for the §5.2 diagnosis
DIAG_REPS=${DIAG_REPS:-100}

out_dir="results/$(hostname)/exp06_software_prefetch"
mkdir -p "$out_dir"
stamp=$(date +%Y%m%d-%H%M%S)-$$   # unique per invocation
summary_csv="$out_dir/$stamp-ablation.csv"
main_csv="$out_dir/$stamp.csv"
raw_csv="$out_dir/$stamp-raw.csv"
ci_csv="$out_dir/$stamp-ci.csv"
k1_raw="$out_dir/$stamp-k1-raw.csv"
svg="$out_dir/$stamp.svg"
tmp_build="/tmp/cpu_sgemm_exp06_pf_$$"
trap 'rm -rf "$tmp_build"' EXIT

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
taskset -c "$CORE" ./build/verify --impl avx2_unroll,avx2_prefetch --threads 1

# Paired Tier 2 comparison between default v5 and v6 (A = avx2_unroll, B = avx2_prefetch).
# Odd sessions run the sizes in the given order, even sessions in reverse.
IFS=, read -ra size_list <<< "$SIZES"
reversed=$(printf '%s\n' "${size_list[@]}" | tac | paste -sd, -)
metas=()
for ((s = 1; s <= SESSIONS; ++s)); do
    sizes=$SIZES
    if (( s % 2 == 0 )); then sizes=$reversed; fi
    meta="$out_dir/$stamp-meta-$s.json"
    metas+=("$meta")
    taskset -c "$CORE" ./build/bench --impl avx2_unroll,avx2_prefetch --design abba \
        --blocks "$BLOCKS" --batch "$BATCH" --sizes "$sizes" --threads 1 \
        --session "exp06-$stamp" --raw "$raw_csv" --csv "$main_csv" --meta "$meta"
    if [[ $BATCH == auto ]]; then
        # Freeze session 1's calibrated K for all later sessions: per-process auto K can
        # land on either side of a boundary (N=256: K=3 or 4) and would split the
        # processes into separate configuration groups in tier2_ci.py.
        BATCH=$(python3 -c 'import json, sys
ks = {}
for e in json.load(open(sys.argv[1]))["batch"]:
    if ks.setdefault(e["N"], e["K"]) != e["K"]:
        sys.exit("N=%d: labels calibrated different K" % e["N"])
print(",".join(f"{n}:{k}" for n, k in sorted(ks.items())))' "$meta")
        echo "exp06: K frozen from session 1 for sessions 2..$SESSIONS: --batch $BATCH"
    fi
done
# Exit 2 (fewer than two processes with complete blocks for some size) stops the script.
python3 scripts/tier2_ci.py "$raw_csv" --meta "${metas[@]}" \
    --base avx2_unroll --new avx2_prefetch \
    --confidence "$CONFIDENCE" --threshold "$THRESHOLD" --csv "$ci_csv"

# §5.2: unaveraged single-call times (K=1, PMU off) for histograms / ECDFs before any
# median is reported. Not part of the interval.
if [[ $DIAG == 1 ]]; then
    taskset -c "$CORE" ./build/bench --impl avx2_unroll,avx2_prefetch --design abba \
        --blocks 1 --batch 1 --pmu off --reps "$DIAG_REPS" --sizes "$SIZES" --threads 1 \
        --session "exp06-$stamp" --raw "$k1_raw" --meta "$out_dir/$stamp-k1-meta.json"
fi

# Single-stream toggles (A_LINES, B_LINES, PACK_A, PACK_B, PREFETCH_C).
configs=(
    "off:0:0:0:0:0"
    "a_only:2:0:1:0:0"
    "b_only:0:2:0:1:0"
    "ab_default:2:2:1:1:0"
    "abc_on:2:2:1:1:1"
)
echo "tag,impl,N,median_s,gflops" > "$summary_csv"
for entry in "${configs[@]}"; do
    IFS=':' read -r tag al bl pa pb pc <<< "$entry"
    rm -rf "$tmp_build"
    flags="-DSGEMM_PREFETCH_A_LINES=$al -DSGEMM_PREFETCH_B_LINES=$bl"
    flags="$flags -DSGEMM_PACK_A_LINES=$pa -DSGEMM_PACK_B_ROWS=$pb -DSGEMM_PREFETCH_C=$pc"
    cmake -S . -B "$tmp_build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_FLAGS="$flags"
    cmake --build "$tmp_build" -j
    # Each ablation build is a different binary: verify it before timing it.
    taskset -c "$CORE" "$tmp_build/verify" --impl avx2_prefetch --threads 1
    abl_csv="$out_dir/$stamp-$tag.csv"
    taskset -c "$CORE" "$tmp_build/bench" --impl avx2_prefetch --sizes "$SIZES" \
        --threads 1 --csv "$abl_csv"
    # Select columns by name: quoted fields such as affinity "0-3,8-11" contain commas.
    python3 -c 'import csv, sys
w = csv.writer(sys.stdout, lineterminator="\n")
for r in csv.DictReader(open(sys.argv[2], newline="")):
    w.writerow([sys.argv[1], r["impl"], r["N"], r["median_s"], r["gflops"]])' \
        "$tag" "$abl_csv" >> "$summary_csv"
done

python3 scripts/plot.py "$main_csv" -o "$svg"
echo "Paired raw: $raw_csv"
echo "Paired summary: $main_csv"
echo "Paired CI: $ci_csv"
if [[ $DIAG == 1 ]]; then echo "K=1 diagnosis raw: $k1_raw"; fi
echo "Ablation summary: $summary_csv"
echo "SVG: $svg"
