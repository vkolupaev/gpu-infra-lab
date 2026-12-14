#!/usr/bin/env bash
# One series of the llm-d prefix-routing experiment, unattended: for each number of concurrent
# conversations M given as an argument, one point on path A (router) and one on path B (bypass).
# The order of the two paths flips from point to point, so neither path always runs first. A failed
# point is logged and the series goes on. Run it inside tmux on the GPU VM, from the repo root.
#
# Usage (settings come from the environment, the M values are the arguments):
#   TAG=cap40k START_WORDS=40000 TURNS=6 QUESTION_WORDS=150 ANSWER_TOKENS=150 PAUSE=30 PAUSE_DIST=exp \
#     bash scripts/llmd-series.sh 3 5 8 11 13
# REPEATS=n runs every point n times (tags -r1 ... -rn); EXTRA_ARGS are passed to the load script
# as is (local tests: --target and --pods). Output: results/raw/<group>/ per point,
# results/<date>-llmd-prefix-routing/points.jsonl, and the log
# results/raw/<date>-llmd-series-<TAG>/series.log (a group of its own, like every raw output).
set -uo pipefail

: "${TAG:?set TAG}" "${START_WORDS:?set START_WORDS}" "${TURNS:?set TURNS}"
QUESTION_WORDS=${QUESTION_WORDS:-150}
ANSWER_TOKENS=${ANSWER_TOKENS:-150}
PAUSE=${PAUSE:-30}
PAUSE_DIST=${PAUSE_DIST:-exp}
REPEATS=${REPEATS:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}
[ "$#" -ge 1 ] || { echo "give the M values as arguments" >&2; exit 2; }

log_dir="results/raw/$(date -u +%F)-llmd-series-${TAG}"
mkdir -p "$log_dir"
log="${log_dir}/series.log"
failed=0
flip=0
{
  echo "== series ${TAG}: S=${START_WORDS} words, K=${TURNS}, pause ${PAUSE} s (${PAUSE_DIST}), M: $*, repeats ${REPEATS}"
  echo "   commit $(git rev-parse --short HEAD), $(date -u +%FT%TZ)"
  for m in "$@"; do
    for r in $(seq "$REPEATS"); do
      if [ "$flip" -eq 0 ]; then paths="router bypass"; else paths="bypass router"; fi
      flip=$((1 - flip))
      for path in $paths; do
        echo "[$(date -u +%FT%TZ)] M=${m} repeat ${r} path ${path}"
        python3 scripts/llmd_load.py --path "$path" --dialogs "$m" --turns "$TURNS" \
          --start-words "$START_WORDS" --question-words "$QUESTION_WORDS" --answer-tokens "$ANSWER_TOKENS" \
          --pause "$PAUSE" --pause-dist "$PAUSE_DIST" --tag "${TAG}-m${m}-r${r}" $EXTRA_ARGS \
          || { echo "!! point failed: M=${m} repeat ${r} path ${path}"; failed=$((failed + 1)); }
      done
    done
  done
  echo "== series ${TAG} done $(date -u +%FT%TZ): ${failed} failed point(s)"
} 2>&1 | tee -a "$log"
