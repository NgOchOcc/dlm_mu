#!/usr/bin/env bash
# SDU on the first 10 RWKU targets, one checkpoint per target. The query mask (top-TOPK% query word groups) is precomputed once per model/target/K.
# Output: saves/rwku_first10/<model>/DiffusionSDU/<hyperparameters>/ ; rerun the same command to resume.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

MODEL="${MODEL:-llada}"
GPUS="${GPUS:-0,1,2,3}"
TOPK="${TOPK:-25}"
EPOCHS="${EPOCHS:-3}"
BETA="${BETA:-1.0}"
BETA_POWER="${BETA_POWER:-3.0}"
BETA_T_MIN="${BETA_T_MIN:-0.1}"
QUERY_FACT_WEIGHT="${QUERY_FACT_WEIGHT:-5.0}"
PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-5.0}"

TOPK="$TOPK" RUN_NAME="topk${TOPK}_ep${EPOCHS}_beta${BETA}_pow${BETA_POWER}_tmin${BETA_T_MIN}_queryfact${QUERY_FACT_WEIGHT}_preservation${PRESERVATION_WEIGHT}${TASK_SUFFIX:-}" \
    bash scripts/dlm/rwku/run_first10.sh "${MODEL}" "${GPUS}" SDU \
    trainer.args.num_train_epochs="${EPOCHS}" \
    trainer.method_args.beta="${BETA}" \
    trainer.method_args.beta_power="${BETA_POWER}" \
    trainer.method_args.beta_t_min="${BETA_T_MIN}" \
    trainer.method_args.query_fact_weight="${QUERY_FACT_WEIGHT}" \
    trainer.method_args.preservation_weight="${PRESERVATION_WEIGHT}" \
    "$@"
