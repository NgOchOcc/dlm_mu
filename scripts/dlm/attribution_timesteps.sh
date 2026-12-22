#!/usr/bin/env bash
# s_t across t on TOFU forget10 for the three 30-epoch SFT models -> saves/attribution/timesteps/<model>.jsonl
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
OUT=saves/attribution/timesteps
for m in LLaDA-8B-Instruct LLaDA-1.5 Dream-v0-Instruct-7B; do
    shift_flag=(); [[ $m == Dream* ]] && shift_flag=(--right-shift)
    python scripts/dlm/attribution_timesteps.py --model-dir saves/finetune/tofu_${m}_retain100_30epochs \
        "${shift_flag[@]}" --out $OUT/${m}_30ep.jsonl "$@"
done
