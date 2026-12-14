#!/usr/bin/env bash
# Baselines GA, NPO, SimNPO, WGA, BST (forget-only, default hyperparameters), LLaDA-8B, TOFU forget10, with the
# paper's DiRU budget: 5 epochs, effective batch 4 GPUs x 4 x 1 = 16 (25 steps/epoch, 125 steps). A checkpoint is
# saved at the end of every epoch (checkpoint-25 ... checkpoint-125) so ||theta_epoch - theta_0||_2 can be
# measured with scripts/dlm/weight_l2.py. The final model is evaluated (NO_EVAL=1 to skip).
# outputs: saves/{unlearn,eval}/forget10/tofu_LLaDA-8B-Instruct_Diffusion<method>_5ep_bs16_ckpt
#
# usage: bash scripts/dlm/tofu/run_baselines_ckpt_4gpu.sh   (on a 4-GPU node; METHODS="GA NPO" to run a subset)
# log: logs/baselines/<method>_5ep_bs16_ckpt.log
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache
export HF_DATASETS_OFFLINE=1
export UNLEARN_ACCEL=configs/accelerate/dlm_config_nooffload_4gpu.yaml UNLEARN_EPOCHS=5 TRAIN_BS=4 GRAD_ACCUM=1
export UNLEARN_SAVE_STRATEGY=epoch UNLEARN_SAVE_TOTAL_LIMIT=5 TASK_SUFFIX=_5ep_bs16_ckpt
mkdir -p logs/baselines

# resumable: skip evaluated methods, only evaluate trained ones (final model saved), train + evaluate the rest
for m in ${METHODS:-GA NPO SimNPO WGA BST}; do
    m=${m#Diffusion}
    task=forget10/tofu_LLaDA-8B-Instruct_Diffusion${m}${TASK_SUFFIX}
    log="logs/baselines/${m}_5ep_bs16_ckpt.log"
    if [[ -f saves/eval/$task/TOFU_SUMMARY.json ]]; then
        echo "[skip] $task already evaluated"
    elif [[ -f saves/unlearn/$task/model.safetensors.index.json ]]; then
        (source scripts/dlm/lib.sh && dlm_config llada 0,1,2,3 && \
            tofu_eval saves/unlearn/$task $task forget10 paths.output_dir=saves/eval/$task) 2>&1 | tee -a "$log"
    else
        bash scripts/dlm/tofu/unlearn.sh llada 0,1,2,3 forget10 "$m" 2>&1 | tee -a "$log"
    fi
done

python scripts/dlm/weight_l2.py saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_Diffusion*_5ep_bs16_ckpt \
    | tee logs/baselines/weight_l2.txt
