#!/usr/bin/env bash
# run_sdu.sh with one checkpoint per epoch and no TOFU eval (default K=50%, beta=10, preserve 0.1).
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

export UNLEARN_ACCEL="${UNLEARN_ACCEL:-configs/accelerate/dlm_config_nooffload_4gpu.yaml}"
export UNLEARN_SAVE_STRATEGY=epoch UNLEARN_SAVE_TOTAL_LIMIT=5 NO_EVAL=1

TOPK="${TOPK:-50}" BETA="${BETA:-10.0}" PRESERVE_WEIGHT="${PRESERVE_WEIGHT:-1.0}" TASK_SUFFIX=_epochckpt \
    bash scripts/dlm/tofu/run_sdu.sh "$@"
