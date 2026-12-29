#!/usr/bin/env bash
# SDU sweep on one TOFU split (LLaDA, 4 GPUs, one run after another). Setting = beta0:gamma[:lambda], lambda default 5.0.
# Resumable: rerun the same command after an eviction; finished settings are skipped, a setting stopped mid-training
# retrains from scratch, one stopped mid-eval only re-evaluates.
set -uo pipefail
cd "$(dirname "$0")/../../.."
SPLIT=${1:?usage: sweep_sdu.sh forget01|forget05|forget10}
SETTINGS=(0.0:5.0 1.0:0.0 1.0:0.2 1.0:0.5 1.0:1.0 1.0:2.0 1.0:5.0 1.0:10.0 5.0:2.0 5.0:5.0 1.0:5.0:0.0 0.0:0.0)
fail=0
for setting in "${SETTINGS[@]}"; do
    IFS=: read -r beta gamma lambda <<< "$setting"
    echo "=== $SPLIT beta0=$beta gamma=$gamma lambda=${lambda:-5.0} ==="
    SPLIT=$SPLIT GPUS=${GPUS:-0,1,2,3} BETA=$beta PRESERVATION_WEIGHT=$gamma QUERY_FACT_WEIGHT=${lambda:-5.0} SKIP_DONE=1 \
        bash scripts/dlm/tofu/run_sdu.sh || { echo "[failed] $SPLIT $setting" >&2; fail=1; }
done
exit $fail
