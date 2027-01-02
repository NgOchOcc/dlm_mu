#!/usr/bin/env bash
# SDU on one TOFU split. The query mask (top-TOPK% query word groups) and the attribution scores are precomputed
# once per model/split/K.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

MODEL="${MODEL:-llada}"
GPUS="${GPUS:-0,1,2,3}"
SPLIT="${SPLIT:-forget10}"
TOPK="${TOPK:-25}"
BETA="${BETA:-10.0}"
PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-0.0}"
MASK_CACHE="saves/sdu_cache/${MODEL}_${SPLIT}_topk${TOPK}.json"
SCORE_CACHE="saves/sdu_cache/${MODEL}_${SPLIT}_topk${TOPK}_score.json"

[[ -f "$SCORE_CACHE" ]] || (
    source scripts/dlm/lib.sh
    dlm_config "$MODEL" "$GPUS"
    mkdir -p saves/sdu_cache
    shift_flag=$([[ $RIGHT_SHIFT == True ]] && echo --right-shift || true)
    [[ -f "$MASK_CACHE" ]] || CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/sdu_precompute.py --model-dir "$SFT_CKPT" \
        --dataset-name "$SPLIT" --num-mc-trials 32 --k-percent-query "$TOPK" --max-length 256 --out "$MASK_CACHE" $shift_flag
    CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/sdu_score_precompute.py --model-dir "$SFT_CKPT" \
        --mask-cache "$MASK_CACHE" --dataset-name "$SPLIT" --out "$SCORE_CACHE" $shift_flag
)

TASK_SUFFIX="_topk${TOPK}_beta${BETA}_preservation${PRESERVATION_WEIGHT}${TASK_SUFFIX:-}" bash scripts/dlm/tofu/unlearn.sh \
    "${MODEL}" "${GPUS}" "${SPLIT}" SDU \
    trainer.method_args.beta="${BETA}" \
    trainer.method_args.preservation_weight="${PRESERVATION_WEIGHT}" \
    trainer.method_args.mask_cache_path="${MASK_CACHE}" \
    trainer.method_args.score_cache_path="${SCORE_CACHE}" \
    "$@"
