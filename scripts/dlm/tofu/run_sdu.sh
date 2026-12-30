#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

MODEL_KEY="${MODEL:-dream}"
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

source scripts/dlm/lib.sh
dlm_config "$MODEL_KEY" "$GPUS"

run_split() {
    local cache="saves/sdu_cache/${tag}_${MODEL_KEY}_${SPLIT}_topk${TOPK}_r${TRIALS}.json"
    local pair beta preserve suffix task epochs rebuild="${OVERWRITE_CACHE:-0}"
    local UNLEARN_EPOCHS="${UNLEARN_EPOCHS:-}"
    tofu_split "$SPLIT"
    epochs="${EPOCHS:-}"
    epochs="${epochs%%[ ,]*}"
    epochs="${epochs:-$UNLEARN_EPOCHS}"

    for pair in "${params[@]}"; do
        read -r beta preserve <<< "$pair"
        suffix="_${tag}_r${TRIALS}_topk${TOPK}_beta${beta}_queryfact${QUERY_FACT_WEIGHT}_preservation${preserve}${TASK_SUFFIX:-}"
        task=$(TASK_SUFFIX="$suffix" tofu_task_name DiffusionSDU "$epochs")
        if flag_on "${SKIP_DONE:-1}" && tofu_eval_complete "$task"; then
            echo "[skip] $task already evaluated"
            continue
        fi

        if [[ ! -f "$cache" || "$rebuild" == 1 ]]; then
            CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/sdu_precompute.py \
                --model-dir "${START_MODEL:-$SFT_CKPT}" --tokenizer-dir "$MODEL_TOKENIZER" \
                --model-family "$MODEL_FAMILY" --dataset-name "$FORGET" --selection "$SELECTION" \
                --num-mc-trials "$TRIALS" --k-percent-query "$TOPK" --max-length 512 --out "$cache"
            rebuild=0
        fi

        echo "SDU $SELECTION $MODEL $SPLIT | beta=$beta preservation_weight=$preserve"
        SKIP_DONE=0 TASK_SUFFIX="$suffix" bash scripts/dlm/tofu/unlearn.sh "$MODEL_KEY" "$GPUS" "$SPLIT" SDU \
            trainer.method_args.selection="$SELECTION" \
            trainer.method_args.beta="$beta" \
            trainer.method_args.query_fact_weight="$QUERY_FACT_WEIGHT" \
            trainer.method_args.preservation_weight="$preserve" \
            trainer.method_args.mask_cache_path="$cache" \
            "$@"
    done
}

if [[ "${1:-}" == --sweep ]]; then
    shift
    # (beta, preservation_weight)
    params=("0 5" "1 0" "1 0.2" "1 0.5" "1 1" "1 2" "1 5" "1 10" "5 2" "5 5")
    export EPOCH_IN_NAME=1

    SPLIT=forget10 EPOCHS=10 run_split "$@"
    SPLIT=forget05 EPOCHS=20 run_split "$@"
    SPLIT=forget01 EPOCHS=40 run_split "$@"
else
    params=("$BETA $PRESERVATION_WEIGHT")
    run_split "$@"
fi
