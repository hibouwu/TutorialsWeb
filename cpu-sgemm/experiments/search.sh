#!/usr/bin/env bash
# Parameter search for one technique (docs/EXPERIMENT_PLAN.md §3): stages A-D in
# scripts/search.py, then the winner is locked into src/sgemm_tuned.h and build/ is rebuilt
# with it. Commit sgemm_tuned.h afterwards. Single-core versions v2-v9.
#   scripts/measure.sh ./experiments/search.sh v6
# Settings (environment): CORE (2), SIZES (128,256,512,1024,2048), ROUNDS (3, stages A-C),
# D_ROUNDS (8), SEED (random), LOCK (1 for a formal run; 0 under QUICK=1 or a forced preflight),
# QUICK=1: smoke test of the script (at most 3 candidates a stage, 1 round, 2 sizes).
# Output: results/<host>/search/<version>/<stamp>/ (results.md, objectives.csv, candidates.csv,
# per-process CSVs, raw.csv, build/verify/bench logs, tuned-section.h, provenance.txt).
set -euo pipefail

cd "$(dirname "$0")/.."
source experiments/lib.sh
V=${1:-}
case $V in
    v[2-9]) ;;
    v1[0-3]) echo "search.sh: multi-core search is not written yet (EXPERIMENT_PLAN §3, §10)" >&2; exit 2 ;;
    *) echo "usage: experiments/search.sh vK   (K = 2..9)" >&2; exit 2 ;;
esac
CORE=${CORE:-2}
QUICK=${QUICK:-0}
if [[ $QUICK == 1 ]]; then
    SIZES=${SIZES:-128,256}; ROUNDS=${ROUNDS:-1}; D_ROUNDS=${D_ROUNDS:-2}
else
    SIZES=${SIZES:-128,256,512,1024,2048}; ROUNDS=${ROUNDS:-3}; D_ROUNDS=${D_ROUNDS:-8}
fi
SEED=${SEED:-$((RANDOM * 32768 + RANDOM))}
EXP_VARS=(V CORE SIZES ROUNDS D_ROUNDS SEED LOCK QUICK)

exp_begin "search-$V" "search/$V" "$@"
if [[ -z ${LOCK:-} ]]; then
    if (( EXP_INFORMAL )) || [[ $QUICK == 1 ]]; then LOCK=0; else LOCK=1; fi
fi
exp_build
work=build/search-$V-$$
EXP_TMP+=("$work")
mkdir -p "$work"
args=("$V" --out "$OUT" --work "$work" --core "$CORE" --sizes "$SIZES" --rounds "$ROUNDS"
      --d-rounds "$D_ROUNDS" --seed "$SEED")
[[ $QUICK == 1 ]] && args+=(--quick)
[[ $LOCK == 1 ]] && args+=(--lock)
python3 scripts/search.py "${args[@]}"
