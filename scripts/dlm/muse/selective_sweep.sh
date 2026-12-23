#!/usr/bin/env bash
# Grid-search the SDU loss balance -- SDU_QUERY_FACT_WEIGHT (query-fact loss)
# and SDU_PRESERVATION_WEIGHT (preservation loss) -- on MUSE, for each model in turn.
#
# Models run one after another (dream first, then llada1.5), and within a model
# the grid points run sequentially, each using every given GPU. Every grid point
# is its own run.sh invocation tagged via RUN_TAG, so checkpoints and eval
# results never collide:
#   saves/eval/muse_{MODEL}_{split}_{Method}_b{SDU_BETA}_qf{qf}_pr{pr}/MUSE_SUMMARY.json
#
# Usage: selective_sweep.sh [models] [gpus] [splits]
#
#   scripts/dlm/muse/selective_sweep.sh
#   scripts/dlm/muse/selective_sweep.sh dream 0,1,2,3
#   scripts/dlm/muse/selective_sweep.sh "dream llada1.5" 0,1,2,3 News
#   PRESERVATION_WEIGHTS="0.1 0.5 1 2 5" scripts/dlm/muse/selective_sweep.sh dream 0,1,2,3
#   PAIRS="0.1:0.5 0.1:1 0.2:1" scripts/dlm/muse/selective_sweep.sh dream 0,1,2,3
set -euo pipefail
# Run from the repository root; see scripts/dlm/muse/run.sh for why this checks
# instead of cd-ing.
if [[ ! -f scripts/dlm/lib.sh ]]; then
    echo "error: run this from the repository root (no scripts/dlm/lib.sh in $PWD)." >&2
    exit 1
fi
source scripts/dlm/lib.sh

# Argument order matches scripts/dlm/rwku/selective_sweep.sh: models first,
# then GPUs. Pass "dream llada1.5" (quoted) to sweep both in turn.
MODELS="${1:-${MODELS:-dream llada1.5}}"
DEVICES="${2:-$GPUS}"
DATA_SPLITS="${3:-${DATA_SPLITS:-News Books}}"

METHOD=DiffusionSDU

QUERY_FACT_WEIGHTS="${QUERY_FACT_WEIGHTS:-0.1}"
PRESERVATION_WEIGHTS="${PRESERVATION_WEIGHTS:-0.1 0.5 1.0 2.0 5.0}"

[[ -n "$DEVICES" ]] || die "no GPUs: pass them as the second argument, e.g. \
    scripts/dlm/muse/selective_sweep.sh dream 0,1,2,3"

# PAIRS names the exact (query_fact_weight, preservation_weight) points to run,
# as a space-separated list of "qf:pr". Use it when the wanted points are not a
# full QUERY_FACT_WEIGHTS x PRESERVATION_WEIGHTS grid -- e.g. a preservation
# sweep at one query-fact weight plus a query-fact sweep at one preservation
# weight, which as a grid would be mostly configurations nobody asked for.
CONFIGS=()
if [[ -n "${PAIRS:-}" ]]; then
    for pair in $PAIRS; do
        [[ "$pair" == *:* ]] || die "PAIRS entries must look like qf:pr, got '$pair'"
        CONFIGS+=("$pair")
    done
else
    for qf in $QUERY_FACT_WEIGHTS; do
        for pr in $PRESERVATION_WEIGHTS; do
            CONFIGS+=("${qf}:${pr}")
        done
    done
fi

LOG_DIR="${LOG_DIR:-logs/muse_${METHOD}_sweep}"
mkdir -p "$LOG_DIR"

echo "=== MUSE selective-unlearning hyperparameter sweep ==="
echo "  method   : ${METHOD}"
echo "  models   : ${MODELS}"
echo "  splits   : ${DATA_SPLITS}"
echo "  gpus     : ${DEVICES}"
if [[ -n "${PAIRS:-}" ]]; then
    echo "  pairs    : ${PAIRS}"
else
    echo "  qweights : ${QUERY_FACT_WEIGHTS}"
    echo "  pweights : ${PRESERVATION_WEIGHTS}"
fi
echo "  runs     : $(( ${#CONFIGS[@]} * $(wc -w <<< "$MODELS") ))"
echo "  logs     : ${LOG_DIR}/"
echo

fail=0
for model in $MODELS; do
    echo "######## ${model} ########"
    index=0
    for cfg in "${CONFIGS[@]}"; do
        qf="${cfg%%:*}"
        pr="${cfg##*:}"
        tag="b${SDU_BETA:-10.0}_qf${qf}_pr${pr}"
        index=$((index + 1))
        log="${LOG_DIR}/${model}_${tag}.log"
        echo "--- [${index}/${#CONFIGS[@]}] query_fact_weight=${qf} preservation_weight=${pr}  (${log})"
        if METHODS="$METHOD" SDU_QUERY_FACT_WEIGHT="$qf" SDU_PRESERVATION_WEIGHT="$pr" RUN_TAG="$tag" \
            bash scripts/dlm/muse/run.sh "$model" "$DEVICES" "$DATA_SPLITS" > "$log" 2>&1
        then
            echo "    done"
        else
            echo "    FAILED (see ${log})"
            fail=1
        fi
    done
    echo
done

exit "$fail"
