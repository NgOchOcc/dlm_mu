#!/usr/bin/env bash
# Word/name attribution on RWKU Stephen King row 0: LLaDA on the first GPU, Dream on the second -> saves/score_analysis/rwku_stephen_king_words/
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
NLUU=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu
export PATH=$NLUU/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_HUB_CACHE=$NLUU/.cache/hf_cache/hub
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
mkdir -p logs/attr_words
GPUS=(${GPUS:-0 1})
MODELS=(llada dream)
for k in 0 1; do
    CUDA_VISIBLE_DEVICES=${GPUS[$k]} python scripts/dlm/attribution_words.py --model ${MODELS[$k]} "$@" \
        > logs/attr_words/${MODELS[$k]}.log 2>&1 &
done
wait
