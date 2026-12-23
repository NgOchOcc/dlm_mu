#!/usr/bin/env bash
# SDU (query-fact 0.1, preservation 1.0, K=TOPK%) for every model and TOFU forget split.
set -euo pipefail
cd "$(dirname "$0")/../../.."

gpus="${1:-0,1,2,3}"
(( $# == 0 )) || shift

for model in dream llada llada1.5; do
    for split in forget01 forget05 forget10; do
        MODEL="$model" GPUS="$gpus" SPLIT="$split" TOPK="${TOPK:-50}" QUERY_FACT_WEIGHT=0.1 PRESERVATION_WEIGHT=1.0 \
            bash scripts/dlm/tofu/run_sdu.sh "$@"
    done
done
