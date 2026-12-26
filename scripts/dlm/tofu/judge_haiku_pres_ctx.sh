#!/usr/bin/env bash
# Haiku 5.5 judge (llm_judge_api.py forget + run_linguistic_utility.py retain/ra/wf, batch 25) on pfacts, pmask0.7, then gamma0 once its eval is done.
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/miniconda3/envs/dllm_unlearn/bin:$PATH
export ANTHROPIC_BASE_URL=https://qgenie-api.qualcomm.com/
export ANTHROPIC_AUTH_TOKEN=$(grep -oP 'ANTHROPIC_AUTH_TOKEN="\K[^"]+' ~/.bash_history | tail -1)
export JUDGE_MODEL=claude-haiku-5-5 JUDGE_BATCH_SIZE=25 JUDGE_WORKERS=2 JUDGE_MAX_RETRIES=3
E=saves/eval/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0
judge() { python src/evals/metrics/llm_judge_api.py --overwrite "$1"; python scripts/dlm/run_linguistic_utility.py --overwrite "$1"; }
judge ${E}_preservation5.0_pfacts
judge ${E}_preservation5.0_pmask0.7
until [[ -f saves/attribution/timesteps_50ep/topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation0.0.log ]]; do sleep 120; done
judge ${E}_preservation0.0
