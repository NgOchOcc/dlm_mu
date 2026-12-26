#!/usr/bin/env bash
# p(gold) and s_t across t for the 50-ep teacher and the SDU β0 0.01/5 schedule runs on forget10 and retain_perturbed.
# Retain K = 50-ep teacher MC top-25% query words, built as in run_sdu.sh. One lane per GPU -> saves/attribution/timesteps_50ep/
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
T50=saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs
RUN=saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk25
SUF=_pow3.0_tmin0.1_queryfact5.0_preservation5.0
OUT=saves/attribution/timesteps_50ep
FC=saves/sdu_cache/llada_forget10_topk25.json
RC=saves/sdu_cache/llada_retain_perturbed_topk25.json
attr() {  # gpu split model-dir cache name
    CUDA_VISIBLE_DEVICES=$1 python scripts/dlm/attribution_timesteps.py --split $2 --model-dir $3 --mask-cache $4 \
        --out $OUT/$5.jsonl >> $OUT/$5.log 2>&1
}
([[ -f $RC ]] || CUDA_VISIBLE_DEVICES=0 python scripts/dlm/sdu_precompute.py --model-dir $T50 --dataset-name retain_perturbed \
    --num-mc-trials 32 --k-percent-query 25 --max-length 256 --out $RC >> $OUT/retain_sdu_precompute.log 2>&1
 attr 0 retain_perturbed $T50 $RC retain_teacher_topk25
 attr 0 retain_perturbed ${RUN}_beta5.0$SUF $RC retain_topk25_beta5.0$SUF) &
(attr 1 forget10 ${RUN}_beta5.0$SUF $FC topk25_beta5.0$SUF
 attr 1 forget10 ${RUN}_beta0.01$SUF $FC topk25_beta0.01$SUF
 while [[ ! -f $RC ]]; do sleep 60; done
 attr 1 retain_perturbed ${RUN}_beta0.01$SUF $RC retain_topk25_beta0.01$SUF) &
wait
