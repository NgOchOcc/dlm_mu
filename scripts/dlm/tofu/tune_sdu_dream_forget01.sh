#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.." || exit 1

export GPUS="${GPUS:-0,1,2,3}" TOPK="${TOPK:-25}"

echo "=== beta sweep (preserve_weight fixed at 0.1) ==="
BETAS="0 1 5 10 15" bash scripts/dlm/tofu/tune_sdu_beta.sh --setting forget01 --model dream

echo "=== preserve_weight sweep (beta fixed at 10.0) ==="
PRESERVES="0.01 0.05 0.1 0.5 1.0" bash scripts/dlm/tofu/tune_sdu_preserve.sh --setting forget01 --model dream
