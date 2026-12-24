#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.." || exit 1

export GPUS="${GPUS:-0,1,2,3}" TOPK="${TOPK:-25}"

echo "=== preservation_weight sweep (query_fact_weight fixed at 1.0) ==="
PRESERVATIONS="0.0 0.1 0.5 1.0 2.0" bash scripts/dlm/tofu/tune_sdu_preservation.sh --setting forget01 --model dream

echo "=== query_fact_weight sweep (preservation_weight fixed at 0.2) ==="
QUERY_FACTS="0.01 0.05 0.1 0.5 1.0" bash scripts/dlm/tofu/tune_sdu_query_fact.sh --setting forget01 --model dream
