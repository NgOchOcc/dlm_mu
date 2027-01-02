#!/usr/bin/env bash
# SDU sweep on the first 10 RWKU targets (one run after another). Setting = beta:preservation.
#   MODEL=dream GPUS=0,1,2,3 bash scripts/dlm/rwku/sweep_sdu.sh
# Resumable: rerun the same command after an eviction; finished targets of each setting are skipped.
set -uo pipefail
cd "$(dirname "$0")/../../.."
export DELETE_CKPT=${DELETE_CKPT:-0}  # keep each target checkpoint
read -ra SETTINGS <<< "${SETTINGS:-10.0:1.0 10.0:0.0 10.0:5.0}"
fail=0
for setting in "${SETTINGS[@]}"; do
    IFS=: read -r beta lambda <<< "$setting"
    echo "=== ${MODEL:-llada} beta=$beta lambda=$lambda ==="
    MODEL=${MODEL:-llada} GPUS=${GPUS:-0,1,2,3} BETA=$beta PRESERVATION_WEIGHT=$lambda \
        bash scripts/dlm/rwku/run_sdu.sh || { echo "[failed] $setting" >&2; fail=1; }
done
exit $fail
