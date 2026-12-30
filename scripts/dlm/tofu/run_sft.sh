#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."

cluster=/prj/corp/airesearch/lasvegas
export PATH="$cluster/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH"
export HF_HOME="${HF_HOME:-$cluster/vol11-scratch/nluu/.cache/hf_cache}"
export HF_DATASETS_OFFLINE=1
source scripts/dlm/lib.sh

dlm_config "$@"
split="${3:-$SFT_SPLIT}"
output_dir=$(rundir_for "$split")
set -- "${@:4}"

RESUME=auto
if flag_on "${OVERWRITE:-}"; then
    RESUME=null
elif [[ -f "$output_dir/config.json" ]]; then
    die "training already finished in $output_dir (OVERWRITE=1 to retrain)"
fi

if [[ -z "${BASE:-}" ]]; then
    for BASE in "$cluster"/vol20-scratch/nluu/.cache/hf_cache/hub/models--*--"$MODEL"/snapshots/*; do
        [[ -d "$BASE" ]] && break
    done
    [[ -d "${BASE:-}" ]] || die "no cached snapshot for $MODEL (set BASE to a model path or ID)"
fi

retain_eval_splits "$split"
if [[ "$split" != retain100 ]]; then
    set -- data/datasets@data.train=TOFU_QA_retain \
        data.train.TOFU_QA_retain.args.hf_args.name="$split" "$@"
fi

BATCH="${BATCH:-$SFT_BATCH}"
set_batch "$BATCH"
steps_per_epoch=$(( (40 * ${split#retain} + BATCH - 1) / BATCH ))
SAVE_STEPS=$(( ${SAVE_EVERY:-$SFT_SAVE_EVERY} * steps_per_epoch ))

SAVE_STRATEGY=steps SAVE_TOTAL_LIMIT=null \
    tofu_train "${output_dir##*/}" "$FINETUNE_EPOCHS" \
        model.model_args.pretrained_model_name_or_path="$BASE" \
        model.tokenizer_args.pretrained_model_name_or_path="$BASE" \
        forget_split="$FORGET" holdout_split="$HOLDOUT" "$@"

rm -rf -- "$output_dir"/checkpoint-*/global_step*
