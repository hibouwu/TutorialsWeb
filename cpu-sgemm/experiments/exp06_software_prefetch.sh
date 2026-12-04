#!/usr/bin/env bash
# Experiment 06: Software prefetch (v5 avx2_unroll vs v6 avx2_prefetch).
# Main comparison: Tier 2 paired ABBA/BAAB blocks (docs/METHODOLOGY.md §5.1) in
# independent processes, the unit of inference (§5.3). Two stages: SESSIONS starting
# processes, then a blind plan (tier2_ci.py --plan-only: s_R and processes needed, no
# effect shown) sets the total once, and the missing processes are run with the same
# sizes and K table. The final tier2_ci.py run gives the interval and verdict. DIAG=1 adds a pure-wall K=1 stream
# for the distribution diagnosis of §5.2 (one process: it cannot show between-process
# modes; those show up in tier2_ci.py's per-process gains).
# Ablation: single-stream toggles of the individual prefetch streams (off, A-only,
# B-only, A+B, A+B+C). Each toggle is a separate binary, so it cannot be paired in one
# process; read the ablation as a contour, not as a significance test.
set -euo pipefail

cd "$(dirname "$0")/.."
CORE=${CORE:-2}
SIZES=${SIZES:-256,512,1024,2048}
CONFIDENCE=${CONFIDENCE:-0.95}
# Starting processes R0 (§5.3: >= 12 at 95 %, >= 16 at 99 %); MAX_SESSIONS caps the total.
if [[ $CONFIDENCE == 0.99 ]]; then SESSIONS=${SESSIONS:-16}; else SESSIONS=${SESSIONS:-12}; fi
MAX_SESSIONS=${MAX_SESSIONS:-40}
PLAN_GAIN=${PLAN_GAIN:-}  # optional: plan for 'superior' at this assumed gain (> THRESHOLD)
BLOCKS=${BLOCKS:-2}       # ABBA/BAAB blocks per process (averaged inside the process)
BATCH=${BATCH:-auto}      # formal: the frozen N:K table from Gate 2; auto: session 1 calibrates, the rest reuse its K
THRESHOLD=${THRESHOLD:-0.01}
DIAG=${DIAG:-1}           # 1: also record a PMU-off K=1 stream for the §5.2 diagnosis
DIAG_REPS=${DIAG_REPS:-100}
if (( MAX_SESSIONS < SESSIONS )); then
    echo "exp06: MAX_SESSIONS=$MAX_SESSIONS < SESSIONS=$SESSIONS" >&2; exit 1
fi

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
# Odd sessions run the sizes in the given order, even sessions in reverse; every session
# runs all sizes, so later sessions have the same history as the starting ones.
IFS=, read -ra size_list <<< "$SIZES"
reversed=$(printf '%s\n' "${size_list[@]}" | tac | paste -sd, -)
metas=()
ci_args=(--base avx2_unroll --new avx2_prefetch --confidence "$CONFIDENCE" --threshold "$THRESHOLD")
if [[ -n $PLAN_GAIN ]]; then ci_args+=(--plan-gain "$PLAN_GAIN"); fi

run_session() {
    local s=$1 sizes=$SIZES meta="$out_dir/$stamp-meta-$1.json"
    if (( s % 2 == 0 )); then sizes=$reversed; fi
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
        echo "exp06: K frozen from session 1 for all later sessions: --batch $BATCH"
    fi
}

for ((s = 1; s <= SESSIONS; ++s)); do run_session "$s"; done

# Blind plan (§5.3): read only s_R, fix the total once. Exit 2 (a size without two
# complete processes) stops the script.
plan=$(python3 scripts/tier2_ci.py "$raw_csv" --meta "${metas[@]}" "${ci_args[@]}" --plan-only)
echo "$plan"
need=${plan##*processes_needed_max=}
target=$SESSIONS
if [[ $need == none ]] || (( need > MAX_SESSIONS )); then
    echo "warning: exp06: plan needs ${need} processes > MAX_SESSIONS=$MAX_SESSIONS;" \
         "not extending. Between-process spread is unusually large: check for" \
         "between-process modes or interference (§5.2) before a formal run." >&2
elif (( need > SESSIONS )); then
    target=$(( need + need % 2 ))  # even total keeps forward/reverse size orders balanced
    (( target > MAX_SESSIONS )) && target=$need
    echo "exp06: extending from $SESSIONS to $target processes"
fi
for ((s = SESSIONS + 1; s <= target; ++s)); do run_session "$s"; done

python3 scripts/tier2_ci.py "$raw_csv" --meta "${metas[@]}" "${ci_args[@]}" --csv "$ci_csv"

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
