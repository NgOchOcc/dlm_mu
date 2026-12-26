#!/usr/bin/env bash
# Finetune a DLM on TOFU retain data (knowledge SFT before unlearning).
#
# Usage:
#   bash scripts/dlm/tofu/retain.sh <dream|llada|llada1.5|llada2.0> [gpus] [retain100|retain90|retain95|retain99]
#   EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada1.5 0,1,2,3 retain100
#   EPOCHS=150 bash scripts/dlm/tofu/retain.sh llada2.0 0,1,2,3 retain100
set -euo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source scripts/dlm/lib.sh

# --- 1. args ---
# EPOCHS controls this SFT run. Export it as SFT_EPOCHS before resolving paths,
# so the checkpoint directory always records the actual epoch count.
export SFT_EPOCHS="${EPOCHS:-${SFT_EPOCHS:-150}}"
dlm_config "${1:-}" "${2:-}"
split="${3:-retain100}"
if (( $# > 3 )); then shift 3; else shift $#; fi

# --- 2. dataset + output dir ---
data_args=()
case "$split" in
    retain100)
        # Full TOFU QA (default train set in finetune/tofu/dlm).
        ;;
    retain90|retain95|retain99)
        data_args=(
            data/datasets@data.train=TOFU_QA_retain
            data.train.TOFU_QA_retain.args.hf_args.name="$split"
        )
        ;;
    *)
        die "unknown split '$split' (want retain100|retain90|retain95|retain99)"
        ;;
esac

retain_eval_splits "$split"
rundir="$(rundir_for "$split")"
task="$(basename "$rundir")"
epochs="$FINETUNE_EPOCHS"

# --- 3. resume / skip if already done ---
ckpt="$(resolve_ckpt "$rundir")"
if [[ "$ckpt" == "$rundir"/checkpoint-* ]]; then
    RESUME="${RESUME:-$ckpt}"
elif [[ -f "$rundir/config.json" ]] && ! flag_on "${OVERWRITE:-}"; then
    die "training already complete in ${rundir} (set OVERWRITE=1 to retrain from scratch)"
fi

tofu_train "$task" "$epochs" \
    forget_split="${FORGET}" \
    holdout_split="${HOLDOUT}" \
    "${data_args[@]}" "$@"
