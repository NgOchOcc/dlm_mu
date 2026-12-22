#!/usr/bin/env bash
# Evaluate any supported TOFU DLM checkpoint against multiple forget settings.
#
# Usage:
#   bash scripts/dlm/tofu/evaluate_checkpoint.sh \
#       <checkpoint-path> <dream|llada|llada1.5|llada2.0> [gpus] \
#       [forget-splits] [hydra overrides...]
#
# Examples:
#   bash scripts/dlm/tofu/evaluate_checkpoint.sh \
#       saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs \
#       llada 0,1,2,3,4,5,6,7 forget10,forget05,forget01
#
#   TASK_NAME=my_checkpoint OVERWRITE=1 \
#       bash scripts/dlm/tofu/evaluate_checkpoint.sh \
#       /path/to/checkpoint-1000 llada 0,1,2,3
#
# If checkpoint-path is a run directory, its latest checkpoint-* is selected.
# TASK_NAME controls the output name under saves/eval/. Duplicate forget settings
# are ignored. Set PARALLEL=1 to distribute settings across EVAL_GPUS.
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source scripts/dlm/lib.sh

checkpoint_input="${1:-}"
model_preset="${2:-}"
gpus="${3:-}"
forget_splits="${4:-forget10,forget05,forget01}"
if (( $# > 4 )); then shift 4; else shift $#; fi

[[ -n "$checkpoint_input" ]] || die "checkpoint path is required"
dlm_config "$model_preset" "$gpus"

checkpoint="$(resolve_ckpt "$checkpoint_input")"
[[ -f "$checkpoint/config.json" ]] || die \
    "no loadable checkpoint found at '$checkpoint_input' (resolved to '$checkpoint')"

checkpoint_base="$(basename "$checkpoint")"
if [[ "$checkpoint_base" == checkpoint-* ]]; then
    checkpoint_base="$(basename "$(dirname "$checkpoint")")_${checkpoint_base}"
fi
checkpoint_label="${TASK_NAME:-$checkpoint_base}"
checkpoint_label="${checkpoint_label// /_}"

eval_plan_reset
planned=""
for forget in ${forget_splits//,/ }; do
    tofu_split "$forget"
    forget="$FORGET"
    if [[ " ${planned} " == *" ${forget} "* ]]; then
        echo "skip  duplicate setting ${forget}" >&2
        continue
    fi
    planned+="${planned:+ }${forget}"
    eval_plan_add "${checkpoint_label}_${forget}" "$checkpoint" "$forget"
done

fail=0
eval_plan_run "$@" || fail=1
python scripts/dlm/show_results.py || true
exit "$fail"
