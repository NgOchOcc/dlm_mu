#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

case "${1:-both}" in
    both) models=(dream llada) ;;
    dream|llada) models=("$1") ;;
    *) echo "Usage: bash $0 [both|dream|llada] [attribution options]" >&2; exit 1 ;;
esac
if (( $# > 0 )); then shift; fi

GPUS="${GPUS:-0}"
source scripts/dlm/lib.sh
tofu_split forget10

for model_key in "${models[@]}"; do
    dlm_config "$model_key" "$GPUS"
    [[ -f "$SFT_CKPT/config.json" ]] || die "missing SFT checkpoint at '$SFT_CKPT'"
    CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python -u scripts/dlm/plot_sdu_attribution.py \
        --selection "${SDU_SELECTION:-hybrid}" --k-percent-query "${TOPK:-25}" \
        --num-mc-trials "${SDU_MC_TRIALS:-32}" "$@" \
        --model-dir "$SFT_CKPT" --tokenizer-dir "$MODEL_TOKENIZER" \
        --model-family "$MODEL_FAMILY" --dataset-name "$FORGET" \
        --out "${OUT_DIR:-saves/sdu_attribution}/$FORGET/$model_key"
done
