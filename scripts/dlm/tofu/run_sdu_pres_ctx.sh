#!/usr/bin/env bash
# Preservation-context variants at beta0=5 pow3 tmin0.1 lambda5 gamma5 K25 on 2 GPUs (effective batch 64):
# pfacts = answer-fact tokens also hidden in the L_p context, pmask0.7 = each answer token also hidden w.p. 0.7.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export GPUS="${GPUS:-0,1}" TRAIN_BS=4 GRAD_ACCUM=8 BETA=5.0
TASK_SUFFIX=_pfacts bash scripts/dlm/tofu/run_sdu.sh trainer.method_args.fact_cache_path=saves/sdu_cache/llada_forget10_facts.json
TASK_SUFFIX=_pmask0.7 bash scripts/dlm/tofu/run_sdu.sh trainer.method_args.preservation_mask_prob=0.7
