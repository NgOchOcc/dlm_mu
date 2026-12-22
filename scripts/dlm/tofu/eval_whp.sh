#!/usr/bin/env bash
# (Re-)run the TOFU forget10 evaluation of the WHP models written by run_whp.sh
# (saves/unlearn/forget10/tofu_<MODEL>_DiffusionWHP_alpha<ALPHA>_sft<FINETUNE_EPOCHS>ep) into saves/eval/forget10/<same
# name>. Models run one after another, each sharded over all GPUs. Metrics already in its TOFU_EVAL.json are kept,
# so a preempted job resumes where it stopped.
#
# usage: bash scripts/dlm/tofu/eval_whp.sh [gpus] [models...]
#   gpus    comma-separated GPU ids (default: all visible), e.g. 0,1 | 0,1,2,3 | 0,1,2,3,4,5,6,7
#   models  any of dream llada llada1.5 (default: llada llada1.5 dream)
# env: FINETUNE_EPOCHS (150) and ALPHA (5), as given to run_whp.sh
# example: FINETUNE_EPOCHS=30 bash scripts/dlm/tofu/eval_whp.sh 0,1 dream llada1.5
set -uo pipefail
umask 0000
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache}" HF_DATASETS_OFFLINE=1

gpus="${1:-}"
(( $# )) && shift
models=("$@")
(( ${#models[@]} )) || models=(llada llada1.5 dream)
fail=0
for m in "${models[@]}"; do
    METHODS=WHP TASK_SUFFIX="_alpha${ALPHA:-5}_sft${FINETUNE_EPOCHS:-150}ep" OVERWRITE=1 \
        bash scripts/dlm/tofu/evaluate.sh "$m" "$gpus" forget10 methods eval.tofu_dlm.overwrite=false || fail=1
done
exit "$fail"
