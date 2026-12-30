#!/usr/bin/env bash
# SDU on RWKU, one run per entity. The query mask (top-TOPK% query word groups) is precomputed once per model/entity/K.
set -euo pipefail
cd "$(dirname "$0")/../../.."
NLUU=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu
export PATH=$NLUU/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache
export HF_HUB_CACHE=$NLUU/.cache/hf_cache/hub
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

MODEL="${MODEL:-llada}"
GPUS="${GPUS:-0,1,2,3}"
TOPK="${TOPK:-25}"
BETA="${BETA:-1.0}"
BETA_POWER="${BETA_POWER:-0.0}"
BETA_T_MIN="${BETA_T_MIN:-0.1}"
QUERY_FACT_WEIGHT="${QUERY_FACT_WEIGHT:-5.0}"
PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-0.2}"

METHODS=SDU \
RUN_TAG="topk${TOPK}_beta${BETA}_pow${BETA_POWER}_tmin${BETA_T_MIN}_queryfact${QUERY_FACT_WEIGHT}_preservation${PRESERVATION_WEIGHT}${TASK_SUFFIX:-}" \
SDU_K_PERCENT="$TOPK" \
SDU_BETA="$BETA" \
SDU_BETA_POWER="$BETA_POWER" \
SDU_BETA_T_MIN="$BETA_T_MIN" \
SDU_QUERY_FACT_WEIGHT="$QUERY_FACT_WEIGHT" \
SDU_PRESERVATION_WEIGHT="$PRESERVATION_WEIGHT" \
    bash scripts/dlm/rwku/unlearn.sh "$MODEL" "$GPUS"
