#!/usr/bin/env bash
# KL(teacher || unlearned) under the fact-ablated query on TOFU forget10 -> saves/prob_analysis/ablated_kl/<run>/
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
RUN=${RUN:-tofu_LLaDA-8B-Instruct_DiffusionSDU_topk25_beta10.0_queryfact1.0_preservation0.2}
TOPK=$(sed -E 's/.*_topk([0-9]+)_.*/\1/' <<< "$RUN")
python scripts/dlm/ablated_kl.py --student saves/unlearn/forget10/$RUN \
    --mask-cache saves/sdu_cache/llada_forget10_topk${TOPK}.json --out saves/prob_analysis/ablated_kl/$RUN "$@"
