#!/usr/bin/env bash
# Sweep SDU's query-mask size K (top-K% most answer-leaking query word groups) on TOFU forget05 with LLaDA-1.5.
# topk_word_indices() rounds to at least one word, so K=0 and K=10 both mask a single group on short queries;
# K=100 masks every group, after which drop_stopwords still removes function words. Evaluated runs are skipped.
#
#   scripts/dlm/tofu/tune_sdu_topk.sh 0,1,2,3
#   TOPKS="20 25 30" MODEL_KIND=dream SETTING=forget01 scripts/dlm/tofu/tune_sdu_topk.sh
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1

gpus="${1:-${GPUS:-0,1,2,3}}"

fail=0
for k in ${TOPKS:-0 10 20 30 40 50 60 70 80 90 100}; do
    MODEL="${MODEL_KIND:-llada1.5}" GPUS="$gpus" SPLIT="${SETTING:-forget05}" TOPK="$k" \
        BETA="${SDU_BETA:-10.0}" QUERY_FACT_WEIGHT="${SDU_QUERY_FACT_WEIGHT:-0.1}" PRESERVATION_WEIGHT="${SDU_PRESERVATION_WEIGHT:-1.0}" SKIP_DONE="${SKIP_DONE:-1}" \
        bash scripts/dlm/tofu/run_sdu.sh || { echo "[failed] K=${k}" >&2; fail=1; }
done

exit "$fail"
