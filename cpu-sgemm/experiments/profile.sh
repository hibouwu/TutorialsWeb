#!/usr/bin/env bash
# Bottleneck profile of one technique with its locked parameters (docs/EXPERIMENT_PLAN.md §4):
# event groups G1-G8 in scripts/profile.py, one perf stat run per group and size.
#   scripts/measure.sh ./experiments/profile.sh v6
#   scripts/measure.sh ./experiments/profile.sh openblas
#   scripts/measure.sh ./experiments/profile.sh openblas_avx2
# Settings (environment): CORE (2), SIZES (512,1023,1024,2048), ALLOW_DEFAULTS=1 to profile the
# source defaults of a version not locked yet (informal), QUICK=1: smoke test (N=256, short runs).
# Output: results/<host>/profile/<version>/<stamp>/ (summary.md, metrics.csv, perf/ raw counts).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
T=${1:-}
case $T in
    openblas|openblas_avx2) impl=$T ;;
    v1[0-3]) echo "profile.sh: multi-core profiling is not written yet (EXPERIMENT_PLAN §4.2 G6)" >&2; exit 2 ;;
    v2b|v[0-9]|v14) impl=${IMPL[$T]} ;;
    *) echo "usage: experiments/profile.sh vK|openblas|openblas_avx2   (K = 0..9, 2b, or 14)" >&2; exit 2 ;;
esac
CORE=${CORE:-2}
QUICK=${QUICK:-0}
if [[ $QUICK == 1 ]]; then SIZES=${SIZES:-256}; else SIZES=${SIZES:-512,1023,1024,2048}; fi
EXP_VARS=(T CORE SIZES QUICK ALLOW_DEFAULTS)

exp_begin "profile-$T" "profile/$T" "$@"
[[ $T == v* ]] && exp_require_locked "$T"
exp_build
args=("$impl" --label "$T" --out "$OUT" --core "$CORE" --sizes "$SIZES")
[[ $QUICK == 1 ]] && args+=(--bench-args "--blocks 1 --warmup 1 --batch 1 --reps 100000 --max-seconds 0.5")
python3 scripts/profile.py "${args[@]}"
