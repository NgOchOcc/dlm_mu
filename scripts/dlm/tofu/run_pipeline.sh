#!/usr/bin/env bash
# Run the required TOFU target-model SFT stage, then unlearn from that checkpoint.
#
# Usage:
#   bash scripts/dlm/tofu/run_pipeline.sh <dream|llada|llada1.5|llada2.0> <gpus> \
#       [forget10|forget05|forget01] [methods]
set -euo pipefail
cd "$(dirname "$0")/../../.." || exit 1
source scripts/dlm/lib.sh

model_preset="${1:-}"
gpus="${2:-}"
split="${3:-forget10}"
methods="${4:-}"
if (( $# > 4 )); then shift 4; else shift $#; fi

export SFT_EPOCHS="${SFT_EPOCHS:-150}"
dlm_config "$model_preset" "$gpus"
sft_checkpoint="$(resolve_ckpt "$SFT_DIR")"

if flag_on "${FORCE_SFT:-}" || [[ ! -f "$sft_checkpoint/config.json" ]]; then
    echo "[stage 1/2] SFT ${MODEL} on TOFU full -> ${SFT_DIR}"
    if flag_on "${FORCE_SFT:-}"; then
        OVERWRITE=1 RESUME=null EPOCHS="$SFT_EPOCHS" \
            bash scripts/dlm/tofu/retain.sh \
            "$model_preset" "$gpus" retain100
    else
        EPOCHS="$SFT_EPOCHS" bash scripts/dlm/tofu/retain.sh \
            "$model_preset" "$gpus" retain100
    fi
else
    echo "[stage 1/2] reuse SFT checkpoint ${sft_checkpoint}"
fi

echo "[stage 2/2] unlearn ${MODEL} on ${split}"
bash scripts/dlm/tofu/unlearn.sh \
    "$model_preset" "$gpus" "$split" "$methods" "$@"
