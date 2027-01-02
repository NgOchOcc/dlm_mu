#!/usr/bin/env bash
# SDU sweep on one TOFU split: LLaDA then Dream over the (beta,lambda) settings in SETTINGS, one run after another (4 GPUs).
# Evals go to saves/eval/tofu/tofu_{LLaDA-8B-Instruct,Dream-v0-Instruct-7B}_DiffusionSDU_topk25_beta<beta>_preservation<lambda>_<split>,
# each judged by Haiku after its generation.
# Resumable: rerun the same command after an eviction; finished settings are skipped, a setting stopped mid-training
# retrains from scratch, one stopped mid-eval only re-evaluates.
set -uo pipefail
cd "$(dirname "$0")/../../.."
SPLIT=${1:?usage: sweep_sdu.sh forget01|forget05|forget10}
read -r -a SETTINGS <<< "${SETTINGS:-0.1,1.0 0.1,2.0 0.1,5.0 1.0,1.0 1.0,2.0 1.0,5.0 10.0,1.0 10.0,2.0 10.0,5.0 10.0,0.0 1.0,0.0}"
fail=0
for model in ${MODELS:-llada dream}; do
    for setting in "${SETTINGS[@]}"; do
        beta=${setting%,*} lambda=${setting#*,}
        echo "=== $SPLIT $model beta=$beta lambda=$lambda ==="
        MODEL=$model SPLIT=$SPLIT GPUS=${GPUS:-0,1,2,3} BETA=$beta PRESERVATION_WEIGHT=$lambda SKIP_DONE=1 \
            bash scripts/dlm/tofu/run_sdu.sh || { echo "[failed] $SPLIT $model beta=$beta lambda=$lambda" >&2; fail=1; }
    done
done
exit $fail
