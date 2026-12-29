#!/usr/bin/env bash
# s_t across t on forget10 + retain_perturbed (training K from sdu_cache), one split per GPU -> saves/score_analysis/<model>/
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
MODEL=${MODEL:-saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs}
OUT=saves/score_analysis/$(basename $MODEL)
mkdir -p $OUT
shift=(); [[ $MODEL == *Dream* ]] && shift=(--right-shift)
GPUS=(${GPUS:-0 1})
SPLITS=(forget10 retain_perturbed)
for k in "${!SPLITS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$((k % ${#GPUS[@]}))]} python scripts/dlm/attribution_score.py --model-dir $MODEL \
        "${shift[@]}" --split ${SPLITS[$k]} --out $OUT "$@" >> $OUT/${SPLITS[$k]}.log 2>&1 &
done
wait
python scripts/dlm/attribution_score.py --model-dir $MODEL --out $OUT
