#!/usr/bin/env bash
# LLM-judge (Qwen3.8-27B on local vLLM) the two L_p context runs, on GPU 1 once its attribution lane is done.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ENVS=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs
export PATH=$ENVS/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache HF_HUB_OFFLINE=1
mkdir -p logs/judge
EVAL=saves/eval/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation5.0
until [[ $(wc -l < saves/attribution/timesteps_50ep/topk25_beta5.0_pow3.0_tmin0.1_queryfact5.0_preservation5.0_pmask0.7.jsonl) -ge 400 ]]; do sleep 60; done
sleep 30
GPUS=1 VLLM_BIN=$ENVS/vllm-judge/bin/vllm bash scripts/dlm/serve_judge.sh > logs/judge/vllm_serve_8000.log 2>&1 &
trap 'bash scripts/dlm/serve_judge.sh stop' EXIT
bash scripts/dlm/serve_judge.sh wait
for d in ${EVAL}_pfacts ${EVAL}_pmask0.7; do
    python scripts/dlm/evaluate_all_llm_judge.py --once --eval-root "$d"
done
