#!/usr/bin/env bash
# Baselines GA, NPO, SimNPO, WGA, BST (forget-only, default hyperparameters), LLaDA-8B, TOFU forget10, with the
# paper's DiRU budget: 5 epochs, effective batch 16 (25 steps/epoch, 125 steps) on any GPU count. A checkpoint is
# saved at the end of every epoch (checkpoint-25 ... checkpoint-125) so ||theta_epoch - theta_0||_2 can be measured
# with scripts/dlm/weight_l2.py. The final model is evaluated. Methods already evaluated are skipped; trained but
# not evaluated ones are only evaluated.
#
# usage: bash scripts/dlm/tofu/run_baselines_ckpt.sh [gpus]
#   gpus  comma-separated GPU ids (default: all visible), e.g. 0,1 | 0,1,2,3 | 0,1,2,3,4,5,6,7
# env: METHODS ("GA NPO SimNPO WGA BST"), FINETUNE_EPOCHS (target epochs, 150), OFFLOAD (1; 0 = no offload, 4+ GPUs)
# outputs: saves/{unlearn,eval}/forget10/tofu_LLaDA-8B-Instruct_Diffusion<method>_5ep_bs16_ckpt
# logs: logs/baselines/<method>_5ep_bs16_ckpt.log, logs/baselines/weight_l2.txt
set -euo pipefail
umask 0000
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache}" HF_DATASETS_OFFLINE=1
source scripts/dlm/lib.sh

dlm_config llada "${1:-}"
set_batch 16
export UNLEARN_EPOCHS=5 UNLEARN_SAVE_STRATEGY=epoch UNLEARN_SAVE_TOTAL_LIMIT=5 TASK_SUFFIX=_5ep_bs16_ckpt
mkdir -p logs/baselines

for m in ${METHODS:-GA NPO SimNPO WGA BST}; do
    m=${m#Diffusion}
    task=forget10/tofu_${MODEL}_Diffusion${m}${TASK_SUFFIX}
    log="logs/baselines/${m}${TASK_SUFFIX}.log"
    if [[ -f saves/eval/$task/TOFU_SUMMARY.json ]]; then
        echo "[skip] $task already evaluated"
    elif [[ -f saves/unlearn/$task/model.safetensors.index.json ]]; then
        tofu_eval "saves/unlearn/$task" "$task" forget10 "paths.output_dir=saves/eval/$task" 2>&1 | tee -a "$log"
    else
        bash scripts/dlm/tofu/unlearn.sh llada "$GPUS" forget10 "$m" 2>&1 | tee -a "$log"
    fi
done

python scripts/dlm/weight_l2.py saves/unlearn/forget10/tofu_${MODEL}_Diffusion*${TASK_SUFFIX} \
    | tee logs/baselines/weight_l2.txt
