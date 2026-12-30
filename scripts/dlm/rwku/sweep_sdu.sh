#!/usr/bin/env bash
# SDU sweep on RWKU for one model (4 GPUs, one run after another). Setting = beta0:gamma:power[:lambda], lambda default 5.0.
# power 0 = constant beta; power 3 = time-adaptive beta_t = beta0 / max(t, 0.1)^3.
# Resumable: rerun the same command after an eviction; finished entities are skipped, one stopped mid-training
# retrains from scratch, one stopped mid-eval only re-evaluates.
set -uo pipefail
cd "$(dirname "$0")/../../.."
MODEL=${1:?usage: sweep_sdu.sh dream|llada|llada1.5}
SETTINGS=(10.0:0.0:0.0 10.0:1.0:0.0 10.0:5.0:0.0 2.0:0.0:3.0 2.0:1.0:3.0 2.0:5.0:3.0)
fail=0
for setting in "${SETTINGS[@]}"; do
    IFS=: read -r beta gamma power lambda <<< "$setting"
    echo "=== $MODEL beta0=$beta power=$power gamma=$gamma lambda=${lambda:-5.0} ==="
    MODEL=$MODEL GPUS=${GPUS:-0,1,2,3} BETA=$beta BETA_POWER=$power PRESERVATION_WEIGHT=$gamma QUERY_FACT_WEIGHT=${lambda:-5.0} \
        NO_SUMMARY=1 \
        bash scripts/dlm/rwku/run_sdu.sh || { echo "[failed] $MODEL $setting" >&2; fail=1; }
done
python3 scripts/dlm/rwku/aggregate.py --setting "${SETTING:-train_v1}" || true
exit $fail
