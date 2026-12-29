#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

MODEL="${MODEL:-dream}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
SPLIT="${SPLIT:-forget10}"
TOPK="${TOPK:-25}"
BETA="${BETA:-1.0}"
QUERY_FACT_WEIGHT="${QUERY_FACT_WEIGHT:-1.0}"
PRESERVATION_WEIGHT="${PRESERVATION_WEIGHT:-0.2}"
TRIALS="${SDU_MC_TRIALS:-32}"

SELECTION="${SDU_SELECTION:-hybrid}"
case "$SELECTION" in
    hybrid) tag=v2_hybrid ;;
    mc)     tag=v2 ;;
    *) echo "SDU_SELECTION must be hybrid or mc" >&2; exit 1 ;;
esac

run_split() {
    local MASK_CACHE="saves/sdu_cache/${tag}_${MODEL}_${SPLIT}_topk${TOPK}_r${TRIALS}.json"

    if [[ ! -f "$MASK_CACHE" || "${OVERWRITE_CACHE:-0}" == 1 ]]; then
        (
            source scripts/dlm/lib.sh
            dlm_config "$MODEL" "$GPUS"
            tofu_split "$SPLIT"
            CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/sdu_precompute.py \
                --model-dir "${START_MODEL:-$SFT_CKPT}" --tokenizer-dir "$MODEL_TOKENIZER" \
                --model-family "$MODEL_FAMILY" --dataset-name "$FORGET" \
                --selection "$SELECTION" --num-mc-trials "$TRIALS" --k-percent-query "$TOPK" --max-length 512 --out "$MASK_CACHE"
        )
    fi

    for pair in "${params[@]}"; do
        read -r beta preserve <<< "$pair"
        echo "SDU $SELECTION $MODEL $SPLIT | beta=$beta preservation_weight=$preserve"
        TASK_SUFFIX="_${tag}_r${TRIALS}_topk${TOPK}_beta${beta}_queryfact${QUERY_FACT_WEIGHT}_preservation${preserve}${TASK_SUFFIX:-}" \
            bash scripts/dlm/tofu/unlearn.sh "$MODEL" "$GPUS" "$SPLIT" SDU \
                trainer.method_args.selection="$SELECTION" \
            trainer.method_args.beta="$beta" \
                trainer.method_args.query_fact_weight="$QUERY_FACT_WEIGHT" \
                trainer.method_args.preservation_weight="$preserve" \
                trainer.method_args.mask_cache_path="$MASK_CACHE" \
                "$@"
    done
}

if [[ "${1:-}" == --sweep ]]; then
    shift
    # (beta, preservation_weight)
    params=("0 5" "1 0" "1 0.2" "1 0.5" "1 1" "1 2" "1 5" "1 10" "5 2" "5 5")
    export SKIP_DONE="${SKIP_DONE:-1}" EPOCH_IN_NAME=1

    SPLIT=forget10 EPOCHS=10 run_split "$@"
    SPLIT=forget05 EPOCHS=20 run_split "$@"
    SPLIT=forget01 EPOCHS=40 run_split "$@"
else
    params=("$BETA $PRESERVATION_WEIGHT")
    run_split "$@"
fi
