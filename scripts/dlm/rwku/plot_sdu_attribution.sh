#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

usage() {
    echo "Usage: bash $0 [both|dream|llada] [attribution options]"
    echo "Plots the first 20 samples in RWKU_DATA_FILE (default: data/rwku_tofu/Batch/1-20.json)."
}

case "${1:-both}" in
    both) models=(dream llada) ;;
    dream|llada) models=("$1") ;;
    --help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 0 )); then shift; fi

export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

GPUS="${GPUS:-0}"
source scripts/dlm/lib.sh

data_file="${RWKU_DATA_FILE:-data/rwku_tofu/Batch/1-20.json}"
[[ -f "$data_file" ]] || die "missing RWKU training corpus: $data_file"
corpus=$(basename "$data_file" .json)

for model_key in "${models[@]}"; do
    _dlm_load model "$model_key"
    CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python -u scripts/dlm/plot_sdu_attribution.py \
        --model-dir "$MODEL_CHECKPOINT" --tokenizer-dir "$MODEL_TOKENIZER" \
        --selection "${SDU_SELECTION:-hybrid}" --k-percent-query "${TOPK:-25}" \
        --num-mc-trials "${SDU_MC_TRIALS:-32}" --num-samples 20 "$@" \
        --model-family "$MODEL_FAMILY" --data-file "$data_file" \
        --dataset-name "rwku_train_$corpus" --split train --question-key question \
        --out "${OUT_DIR:-saves/sdu_attribution}/rwku/train/$corpus/$model_key"
done
