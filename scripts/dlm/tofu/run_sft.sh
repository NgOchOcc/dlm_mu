#!/usr/bin/env bash
# TOFU SFT of a base masked-diffusion model: the target model the unlearning methods start from (retain100 = TOFU
# full, 4000 QA) or a retain reference model (retain90/95/99). Loss: masked-diffusion CE on the answer tokens with
# t ~ U(0, 1), weighted 1/t (experiment=finetune/tofu/dlm: LR 1e-5, 1 warmup epoch, linear decay).
#
# usage: bash scripts/dlm/tofu/run_sft.sh <dream|llada|llada1.5> [gpus] [split] [hydra overrides...]
#   gpus   comma-separated GPU ids (default: all visible), e.g. 0,1 | 0,1,2,3 | 0,1,2,3,4,5,6,7
#   split  retain100 (default) | retain90 | retain95 | retain99
# env:
#   FINETUNE_EPOCHS  training epochs (150); output saves/finetune/tofu_<MODEL>_<split>_<FINETUNE_EPOCHS>epochs,
#                    the dir the unlearning scripts use as target when run with the same FINETUNE_EPOCHS
#   SAVE_EVERY       keep the model every N epochs as <output>/checkpoint-<step> (5); only the newest keeps its
#                    optimizer state (for resuming)
#   BATCH            effective batch (128 = 32 steps/epoch on TOFU full); per-device batch x grad accumulation
#                    follow from the GPU count, so any GPU count trains the same schedule
#   BASE             base model dir or HF id (default: the base snapshot in nluu's HF cache)
#   OFFLOAD          1 = ZeRO-3 with CPU offload (default), 0 = no offload (faster; 8B needs 4+ 80 GB GPUs)
#   OVERWRITE=1      train from scratch even if the output dir holds a finished or partial run
# A stopped run resumes from its newest checkpoint when the same command is run again.
# example: FINETUNE_EPOCHS=150 OFFLOAD=0 bash scripts/dlm/tofu/run_sft.sh llada 0,1,2,3,4,5,6,7
set -euo pipefail
umask 0000
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache}" HF_DATASETS_OFFLINE=1
source scripts/dlm/lib.sh

dlm_config "${1:-}" "${2:-}"
split="${3:-retain100}"
if (( $# > 3 )); then shift 3; else shift $#; fi
out="$(rundir_for "$split")"
set_batch "${BATCH:-128}"
BASE="${BASE:-$(ls -d /prj/corp/airesearch/lasvegas/vol20-scratch/nluu/.cache/hf_cache/hub/models--*--"${MODEL}"/snapshots/* | head -1)}"

data_args=()
if [[ "$split" == retain100 ]]; then
    tofu_split unlearn90
else
    tofu_split "unlearn${split#retain}"
    data_args=(data/datasets@data.train=TOFU_QA_retain data.train.TOFU_QA_retain.args.hf_args.name="$split")
fi

if flag_on "${OVERWRITE:-}"; then
    RESUME=null
elif [[ -f "$out/config.json" ]]; then
    die "training already finished in $out (OVERWRITE=1 to retrain)"
else
    RESUME=auto
fi

# optimizer steps per epoch: ceil(ceil(rows / (per-device batch x GPUs)) / grad accumulation); TOFU full has 4000 rows
n=$(ngpus "$GPUS")
rows=$(( 40 * ${split#retain} ))
steps=$(( ( (rows + TRAIN_BS * n - 1) / (TRAIN_BS * n) + GRAD_ACCUM - 1) / GRAD_ACCUM ))
echo "SFT $MODEL from $BASE on $split: $FINETUNE_EPOCHS epochs, batch $TRAIN_BS x $GRAD_ACCUM x $n GPUs," \
     "$steps steps/epoch, checkpoint every $(( ${SAVE_EVERY:-5} * steps )) steps -> $out"

prune() { ls -d "$out"/checkpoint-*/global_step* 2>/dev/null | sort -V | head -n -1 | xargs -r rm -rf; }
( while sleep 600; do prune || true; done ) > /dev/null 2>&1 &
pruner=$!
trap 'pkill -P $pruner' EXIT

SAVE_STRATEGY=steps SAVE_STEPS=$(( ${SAVE_EVERY:-5} * steps )) SAVE_TOTAL_LIMIT=null \
    tofu_train "$(basename "$out")" "$FINETUNE_EPOCHS" \
    model.model_args.pretrained_model_name_or_path="$BASE" \
    model.tokenizer_args.pretrained_model_name_or_path="$BASE" \
    forget_split="$FORGET" holdout_split="$HOLDOUT" "${data_args[@]}" "$@"
rm -rf "$out"/checkpoint-*/global_step*
