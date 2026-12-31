#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

usage() {
    echo "Usage: bash $0 [both|dream|llada] [attribution options]"
    echo "Plots the first 20 samples in RWKU_DATA_FILE (default: data/rwku_tofu/Batch/1-20.json)."
    echo "Set RWKU_SOURCE_DIR to a local RWKU Target directory to prepare the default corpus offline."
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
if [[ ! -f "$data_file" && -z "${RWKU_DATA_FILE:-}" ]]; then
    echo "Preparing RWKU training corpus: $data_file"
    prepare_args=(--batch-size 20)
    if [[ -n "${RWKU_SOURCE_DIR:-}" ]]; then
        prepare_args+=(--source-dir "$RWKU_SOURCE_DIR")
    fi
    python3 scripts/dlm/rwku/prepare_data.py "${prepare_args[@]}" \
        || die "could not prepare RWKU training data; set RWKU_DATA_FILE or RWKU_SOURCE_DIR"
fi
[[ -f "$data_file" ]] || die "missing RWKU training corpus: $data_file"
corpus=$(basename "$data_file" .json)

for model_key in "${models[@]}"; do
    _dlm_load model "$model_key"
    CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python -u scripts/dlm/plot_sdu_attribution.py \
        --model-dir "$MODEL_CHECKPOINT" --tokenizer-dir "$MODEL_TOKENIZER" \
        --selection "${SDU_SELECTION:-hybrid}" --k-percent-query "${TOPK:-25}" \
        --num-mc-trials "${SDU_MC_TRIALS:-32}" --num-samples 20 --auto-labels "$@" \
        --model-family "$MODEL_FAMILY" --data-file "$data_file" \
        --dataset-name "rwku_train_$corpus" --split train --question-key question \
        --out "${OUT_DIR:-saves/sdu_attribution}/rwku/train/$corpus/$model_key"
done
