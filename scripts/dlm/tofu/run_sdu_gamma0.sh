#!/usr/bin/env bash
# gamma0 (no L_p) at beta0=5 pow3 tmin0.1 lambda5 K25 on 2 GPUs (effective batch 64), then p(gold) and s_t across t on forget10.
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
export GPUS="${GPUS:-0,1}" TRAIN_BS=4 GRAD_ACCUM=8 BETA=5.0 PRESERVATION_WEIGHT=0.0
bash scripts/dlm/tofu/run_sdu.sh
NAME=topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation0.0
OUT=saves/attribution/timesteps_50ep
CUDA_VISIBLE_DEVICES=0 python scripts/dlm/attribution_timesteps.py --split forget10 \
    --model-dir saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_$NAME \
    --mask-cache saves/sdu_cache/llada_forget10_topk25.json --out $OUT/$NAME.jsonl >> $OUT/$NAME.log 2>&1
