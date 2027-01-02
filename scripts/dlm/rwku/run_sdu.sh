#!/usr/bin/env bash
# SDU on the first 10 RWKU targets, one checkpoint per target. The query mask (top-TOPK% query word groups) and the attribution
# scores are precomputed once per model/target/K.
# Output: saves/RWKU/<model>/DiffusionSDU/<hyperparameters>/ ; rerun the same command to resume.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MODEL="${MODEL:-llada}"
GPUS="${GPUS:-0,1,2,3}"
TOPK="${TOPK:-50}"
EPOCHS="${EPOCHS:-3}"
BETA="${BETA:-10.0}"
PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-0.0}"

TOPK="$TOPK" RUN_NAME="topk${TOPK}_ep${EPOCHS}_beta${BETA}_preservation${PRESERVATION_WEIGHT}${TASK_SUFFIX:-}" \
    bash scripts/dlm/rwku/run_first10.sh "${MODEL}" "${GPUS}" SDU \
    trainer.args.num_train_epochs="${EPOCHS}" \
    trainer.method_args.beta="${BETA}" \
    trainer.method_args.preservation_weight="${PRESERVATION_WEIGHT}" \
    "$@"
