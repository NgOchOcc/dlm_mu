#!/usr/bin/env bash
# SDU (beta=10, preserve 0.1, K=TOPK%) for every model and TOFU forget split.
set -euo pipefail
cd "$(dirname "$0")/../../.."

gpus="${1:-0,1,2,3}"
(( $# == 0 )) || shift

for model in dream llada llada1.5; do
    for split in forget01 forget05 forget10; do
        MODEL="$model" GPUS="$gpus" SPLIT="$split" TOPK="${TOPK:-25}" BETA=10.0 PRESERVE_WEIGHT=0.1 \
            bash scripts/dlm/tofu/run_sdu.sh "$@"
    done
done
