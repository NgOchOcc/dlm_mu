#!/usr/bin/env bash
# top_tokens.py on TOFU forget10 for one model: top_tokens.sh <llada|dream> <gpu>
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=$2
case $1 in
    llada) MODEL=saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs; shift_flag=() ;;
    dream) MODEL=saves/finetune/tofu_Dream-v0-Instruct-7B_retain100_50epochs; shift_flag=(--right-shift) ;;
    *) echo "usage: $0 <llada|dream> <gpu>" >&2; exit 1 ;;
esac
CACHE=saves/sdu_cache/$1_forget10_topk25.json
[[ -f $CACHE ]] || python scripts/dlm/sdu_precompute.py --model-dir $MODEL --dataset-name forget10 \
    --num-mc-trials 32 --k-percent-query 25 --max-length 256 --out $CACHE "${shift_flag[@]}"
python scripts/dlm/top_tokens.py --model-dir $MODEL "${shift_flag[@]}" --mask-cache $CACHE \
    --out saves/score_analysis/top_tokens/$1
