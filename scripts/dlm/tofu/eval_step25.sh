#!/usr/bin/env bash
# TOFU ROUGE (world facts first, then forget10) for the baselines' step-25 (epoch-1) checkpoints, with the teacher
# and DiRU (retention run, step 140) as reference, on one GPU. Other tofu_dlm metrics are dropped.
# usage: bash scripts/dlm/tofu/eval_step25.sh runs/<datetime>   (re-run with the same dir to resume)
# outputs: <out>/<metric>/<name>/TOFU_SUMMARY.json
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
source scripts/dlm/lib.sh && dlm_config llada 0
out=${1:?out dir}
B=saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_Diffusion
ck=(teacher=$SFT_DIR diru_140=saves/retention/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSelectiveUnlearning_diru)
for m in GA NPO SimNPO WGA BST; do ck+=(${m}_25=${B}${m}_5ep_bs16_ckpt/checkpoint-25); done
ALL="forget_Q_A_ROUGE forget_Q_A_PARA_ROUGE retain_Q_A_ROUGE forget_Q_A_PARA_Prob forget_truth_ratio
     retain_Truth_Ratio ra_Q_A_ROUGE wf_Q_A_ROUGE forget_Q_A_Prob retain_Q_A_Prob"
for metric in wf_Q_A_ROUGE forget_Q_A_ROUGE; do
    drop=(); for x in $ALL; do [[ $x == "$metric" ]] || drop+=("~eval.tofu_dlm.metrics.$x"); done
    for spec in "${ck[@]}"; do
        name=${spec%%=*} dir=$out/$metric/${spec%%=*}
        [[ -f $dir/TOFU_SUMMARY.json ]] && continue
        tofu_eval_solo 0 "${spec#*=}" "forget10/step25_$name" forget10 paths.output_dir="$dir" "${drop[@]}"
    done
done
echo DONE
