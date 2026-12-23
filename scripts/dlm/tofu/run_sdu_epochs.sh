#!/usr/bin/env bash
# run_sdu.sh with one checkpoint per epoch and no TOFU eval (query-fact 1.0, preservation 1.0) for K=25,50,75,100, then the
# per-epoch fact-token top-10 charts (model p and that model's target q*) in saves/prob_analysis/retained_fact_forgetness/K_<K>.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1

export UNLEARN_ACCEL="${UNLEARN_ACCEL:-configs/accelerate/dlm_config_nooffload.yaml}"
export UNLEARN_SAVE_STRATEGY=epoch UNLEARN_SAVE_TOTAL_LIMIT=5 NO_EVAL=1
BETA="${BETA:-10.0}" QUERY_FACT_WEIGHT="${QUERY_FACT_WEIGHT:-1.0}" PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-1.0}"

for k in 25 50 75 100; do
    TOPK="$k" BETA="$BETA" QUERY_FACT_WEIGHT="$QUERY_FACT_WEIGHT" PRESERVATION_WEIGHT="$PRESERVATION_WEIGHT" TASK_SUFFIX=_epochckpt \
        bash scripts/dlm/tofu/run_sdu.sh "$@"
    python scripts/dlm/fact_topk_epochs.py --k "$k" --beta "$BETA" \
        --run "saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk${k}_beta${BETA}_queryfact${QUERY_FACT_WEIGHT}_preservation${PRESERVATION_WEIGHT}_epochckpt" \
        --out "saves/prob_analysis/retained_fact_forgetness/K_${k}"
done
