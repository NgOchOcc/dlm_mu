#!/usr/bin/env bash
# Assumption 1 in the theorem setting -> saves/structural_independence/<model>/ (GPUS="0 1" runs one shard per GPU)
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
MODEL=${MODEL:-saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs}
OUT=saves/structural_independence/$(basename $MODEL)
shift=(); [[ $MODEL == *Dream* ]] && shift=(--right-shift)
GPUS=(${GPUS:-0})
for k in "${!GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPUS[$k]} python scripts/dlm/structural_independence.py --model $MODEL "${shift[@]}" \
        --shards ${#GPUS[@]} --shard $k --out $OUT "$@" &
done
wait
python scripts/dlm/structural_independence.py --model $MODEL --out $OUT "$@"
