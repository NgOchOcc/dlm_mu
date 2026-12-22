#!/usr/bin/env bash
# WHP baseline (Eldan & Russinovich 2023, arXiv:2310.02238) on TOFU forget10 for a masked-diffusion model. It starts
# from the same TOFU target model as the other unlearning methods (lib.sh SFT_DIR in this repo):
#   1. reinforced model: the target fine-tuned 3 more epochs on forget10
#   2. generic labels:   Eq. (1) + anchored-term translations + consistency rules (scripts/dlm/whp_generic_labels.py)
#   3. unlearning:       fine-tune the target on forget10 towards the generic labels
#   4. TOFU evaluation   (inside unlearn.sh)
# Stages whose outputs exist are skipped, so rerunning the same command continues after a preemption.
#
# usage: bash scripts/dlm/tofu/run_whp.sh <dream|llada|llada1.5> [gpus]
#   gpus  comma-separated GPU ids (default: all visible), e.g. 0,1 | 0,1,2,3 | 0,1,2,3,4,5,6,7
# env:
#   FINETUNE_EPOCHS  target model saves/finetune/tofu_<MODEL>_retain100_<FINETUNE_EPOCHS>epochs (150)
#   ALPHA            alpha in Eq. (1) (5)
#   UNLEARN_EPOCHS   unlearning epochs (20)
#   BATCH            effective batch of stages 1 and 3 (64); per-device batch x grad accumulation follow from the GPU count
#   OFFLOAD          1 = ZeRO-3 with CPU offload (default), 0 = no offload (faster; 8B needs 4+ 80 GB GPUs)
# outputs, with T = tofu_<MODEL>_retain100_<FINETUNE_EPOCHS>epochs:
#   saves/finetune/T_forget10_reinforced, saves/whp/T_forget10_alpha<ALPHA>.json,
#   saves/{unlearn,eval}/forget10/tofu_<MODEL>_DiffusionWHP_alpha<ALPHA>_sft<FINETUNE_EPOCHS>ep
# example: for m in llada llada1.5 dream; do FINETUNE_EPOCHS=30 bash scripts/dlm/tofu/run_whp.sh $m 0,1,2,3; done
set -euo pipefail
umask 0000
cd "$(dirname "$0")/../../.."
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache}" HF_DATASETS_OFFLINE=1
source scripts/dlm/lib.sh

dlm_config "${1:-}" "${2:-}"
set_batch "${BATCH:-64}"
ALPHA="${ALPHA:-5}"
target="$(basename "$SFT_DIR")"
reinf="saves/finetune/${target}_forget10_reinforced"
labels="saves/whp/${target}_forget10_alpha${ALPHA}.json"
echo "WHP $MODEL: target $SFT_CKPT, batch $TRAIN_BS x $GRAD_ACCUM x $(ngpus "$GPUS") GPUs"

[[ -f "$reinf/config.json" ]] || TRAIN_EXP=finetune/tofu/dlm_reinforce SAVE_STRATEGY=no \
    tofu_train "$(basename "$reinf")" 3 \
    model.model_args.pretrained_model_name_or_path="$SFT_CKPT" \
    model.tokenizer_args.pretrained_model_name_or_path="$SFT_CKPT"

shift_flag=()
[[ "$RIGHT_SHIFT" == True ]] && shift_flag=(--right-shift)
mkdir -p saves/whp
[[ -f "$labels" ]] || CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/whp_generic_labels.py \
    --baseline "$SFT_CKPT" --reinforced "$reinf" --alpha "$ALPHA" "${shift_flag[@]}" --out "$labels"

SKIP_DONE=1 START_MODEL="$SFT_CKPT" TASK_SUFFIX="_alpha${ALPHA}_sft${FINETUNE_EPOCHS}ep" UNLEARN_EPOCHS="${UNLEARN_EPOCHS:-20}" \
    bash scripts/dlm/tofu/unlearn.sh "$1" "$GPUS" forget10 WHP \
    trainer.method_args.generic_labels_path="$labels"
