#!/usr/bin/env bash
# run_sdu.sh + CF_PRESERVE_WEIGHT * KL(p_theta0 || p_theta) under the fact-ablated query M(x;K) at forget positions.
# Same variables as run_sdu.sh; the run name gets _cfpreserve<CF_PRESERVE_WEIGHT> after _preserve<PRESERVE_WEIGHT>.
set -euo pipefail
set -euo pipefail
set -euo pipefail
cd "$(dirname "$0")/../../.."

export MODEL="${MODEL:-llada}"
export GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
export SPLIT="${SPLIT:-forget10}"
export TOPK="${TOPK:-50}"
export BETA="${BETA:-10.0}"
export PRESERVE_WEIGHT="${PRESERVE_WEIGHT:-1.0}"
CF_PRESERVE_WEIGHT="${CF_PRESERVE_WEIGHT:-30.0}"

TASK_SUFFIX="_cfpreserve${CF_PRESERVE_WEIGHT}${TASK_SUFFIX:-}" bash scripts/dlm/tofu/run_sdu.sh \
    trainer.method_args.cf_preserve_weight="${CF_PRESERVE_WEIGHT}" \
    "$@"