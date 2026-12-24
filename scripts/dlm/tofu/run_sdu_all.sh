#!/usr/bin/env bash
# SDU (query-fact 1.0, preservation 0.2, K=TOPK%) for every model and TOFU forget split.
set -euo pipefail
cd "$(dirname "$0")/../../.."

gpus="${1:-0,1,2,3}"
(( $# == 0 )) || shift

for model in dream llada llada1.5; do
    for split in forget01 forget05 forget10; do
        MODEL="$model" GPUS="$gpus" SPLIT="$split" TOPK="${TOPK:-25}" QUERY_FACT_WEIGHT=1.0 PRESERVATION_WEIGHT=0.2 \
            bash scripts/dlm/tofu/run_sdu.sh "$@"
    done
done
