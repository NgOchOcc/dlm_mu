#!/usr/bin/env bash
# p(gold) and s_t across t on forget10 for the L_p context runs (pfacts, pmask0.7); lane 0 then finishes the β0=5 baseline cache.
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
RUN=saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation5.0
NAME=topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation5.0
OUT=saves/attribution/timesteps_50ep
attr() {  # gpu model-dir name
    CUDA_VISIBLE_DEVICES=$1 python scripts/dlm/attribution_timesteps.py --split forget10 --model-dir $2 \
        --mask-cache saves/sdu_cache/llada_forget10_topk25.json --out $OUT/$3.jsonl >> $OUT/$3.log 2>&1
}
(attr 0 ${RUN}_pfacts ${NAME}_pfacts; attr 0 $RUN $NAME) &
(attr 1 ${RUN}_pmask0.7 ${NAME}_pmask0.7) &
wait
