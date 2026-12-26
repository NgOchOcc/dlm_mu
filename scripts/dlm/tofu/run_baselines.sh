#!/usr/bin/env bash
# Train every unlearning baseline on one TOFU split, saving a checkpoint every
# SAVE_EVERY epochs and evaluating each checkpoint once training has finished.
#
# Usage:
#   bash scripts/dlm/tofu/run_baselines.sh [dream|llada] [gpus] [extra hydra overrides...]
#
# Environment (defaults):
#   SPLIT=forget10  EPOCHS=10  SAVE_EVERY=1
#   METHODS="GA NPO SimNPO WGA BST FLAT WHP"
#   WHP_LABELS=saves/whp/<model>_<split>_labels.json   (required by WHP)
#   OVERWRITE=1    re-evaluate checkpoints that already have a TOFU_SUMMARY.json
#   KEEP_CKPTS=0   delete the intermediate checkpoints after they are evaluated
#
# One run per method is trained for EPOCHS epochs under a single LR schedule
# (not restarted every SAVE_EVERY epochs). Checkpoints land in
#   saves/unlearn/<split>/tofu_<Model>_Diffusion<M>_<EPOCHS>epochs/checkpoint-*
# and results in
#   saves/eval/<split>/tofu_<Model>_Diffusion<M>_<EPOCHS>epochs_ep<1|2|...>
# Rerunning resumes: finished training and finished evals are skipped.
set -uo pipefail
umask 0000
cd "$(dirname "$0")/../../.." || exit 1
source scripts/dlm/lib.sh

MODEL_KEY="${1:-dream}"
GPUS_ARG="${2:-}"
if (( $# > 2 )); then shift 2; else shift $#; fi

SPLIT="${SPLIT:-forget10}"
EPOCHS="${EPOCHS:-10}"
SAVE_EVERY="${SAVE_EVERY:-1}"
METHODS="${METHODS:-GA NPO SimNPO WGA BST FLAT WHP}"
OUTPUT_ROOT="${OUTPUT_ROOT:-saves}"
export EPOCHS OUTPUT_ROOT

(( SAVE_EVERY > 0 && EPOCHS % SAVE_EVERY == 0 )) || die "EPOCHS ($EPOCHS) must be a multiple of SAVE_EVERY ($SAVE_EVERY)"
dlm_config "$MODEL_KEY" "$GPUS_ARG"
tofu_split "$SPLIT"
WHP_LABELS="${WHP_LABELS:-${OUTPUT_ROOT}/whp/${MODEL_KEY}_${FORGET}_labels.json}"
export WHP_LABELS

# Save every SAVE_EVERY epochs as an exact step count. (A fractional save_steps
# would be ceil'd by HF and can drift by one step through float rounding.)
case "$FORGET" in forget10) n_forget=400 ;; forget05) n_forget=200 ;; forget01) n_forget=40 ;; esac
ngpu=$(ngpus "$GPUS")
batches=$(( (n_forget + TRAIN_BS * ngpu - 1) / (TRAIN_BS * ngpu) ))
steps_per_epoch=$(( (batches + GRAD_ACCUM - 1) / GRAD_ACCUM ))
save_steps=$(( steps_per_epoch * SAVE_EVERY ))
n_ckpts=$(( EPOCHS / SAVE_EVERY ))
echo "split=$FORGET model=$MODEL epochs=$EPOCHS steps/epoch=$steps_per_epoch save_steps=$save_steps checkpoints=$n_ckpts"

# Epoch (rounded) a checkpoint was written at, from its own trainer_state.json.
ckpt_epoch() {
    python - "$1" <<'PY'
import json, sys
state = json.load(open(sys.argv[1] + "/trainer_state.json"))
print(round(state["epoch"]))
PY
}

# Why a method cannot run, or nothing if it can.
unavailable_reason() {
    local m=$1
    [[ -f "configs/trainer/Diffusion${m}.yaml" ]] || { echo "no configs/trainer/Diffusion${m}.yaml (trainer not implemented)"; return; }
    grep -q "_register_trainer(Diffusion${m})" src/trainer/__init__.py \
        || { echo "Diffusion${m} is not registered in src/trainer/__init__.py"; return; }
    if [[ "$m" == WHP && ! -f "$WHP_LABELS" ]]; then
        echo "missing generic labels at $WHP_LABELS (set WHP_LABELS)"
    fi
}

ran=(); skipped=(); failed=()
for m in $METHODS; do
    m="${m#Diffusion}"
    if reason="$(unavailable_reason "$m")"; [[ -n "$reason" ]]; then
        echo "[skip] $m: $reason" >&2
        skipped+=("$m ($reason)")
        continue
    fi

    task="${FORGET}/tofu_${MODEL}_Diffusion${m}_${EPOCHS}epochs"
    run_dir="${OUTPUT_ROOT}/unlearn/${task}"
    n_done=$(find "$run_dir" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null | wc -l)

    n_eval=$(find "${OUTPUT_ROOT}/eval/${FORGET}" -maxdepth 2 -path "*/tofu_${MODEL}_Diffusion${m}_${EPOCHS}epochs_ep*/TOFU_SUMMARY.json" 2>/dev/null | wc -l)

    if (( n_done >= n_ckpts || n_eval >= n_ckpts )); then
        echo "[train] $m: $n_done checkpoints / $n_eval evals already present, skipping training"
    else
        echo "[train] $m -> $run_dir"
        UNLEARN_EPOCHS="$EPOCHS" TASK_SUFFIX="_${EPOCHS}epochs" NO_EVAL=1 \
        UNLEARN_SAVE_STRATEGY=steps UNLEARN_SAVE_TOTAL_LIMIT="$n_ckpts" \
            bash scripts/dlm/tofu/unlearn.sh "$MODEL_KEY" "$GPUS" "$SPLIT" "$m" \
            "+trainer.args.save_steps=${save_steps}" "$@" \
            || { echo "[fail] training $m" >&2; failed+=("$m: train"); continue; }
    fi

    mapfile -t ckpts < <(find "$run_dir" -maxdepth 1 -name 'checkpoint-*' -type d | sort -t- -k2 -n)
    for ckpt in "${ckpts[@]}"; do
        epoch=$(ckpt_epoch "$ckpt") || { failed+=("$m: no trainer_state in $ckpt"); continue; }
        (( epoch % SAVE_EVERY == 0 )) || { echo "[warn] $ckpt is at epoch $epoch, not a multiple of $SAVE_EVERY; skipping" >&2; continue; }
        eval_task="${task}_ep${epoch}"
        if ! flag_on "${OVERWRITE:-}" && [[ -f "${OUTPUT_ROOT}/eval/${eval_task}/TOFU_SUMMARY.json" ]]; then
            echo "[skip] ${eval_task} already evaluated"
            continue
        fi
        echo "[eval] $m epoch $epoch"
        if tofu_eval "$ckpt" "$eval_task" "$FORGET" "paths.output_dir=${OUTPUT_ROOT}/eval/${eval_task}"; then
            flag_on "${KEEP_CKPTS:-1}" || rm -rf "$ckpt"
        else
            echo "[fail] eval $m epoch $epoch" >&2; failed+=("$m: eval ep$epoch")
        fi
    done
    ran+=("$m")
done

echo
echo "== summary =="
echo "ran:     ${ran[*]:-none}"
(( ${#skipped[@]} )) && printf 'skipped: %s\n' "${skipped[@]}"
(( ${#failed[@]} ))  && { printf 'FAILED:  %s\n' "${failed[@]}"; exit 1; }
exit 0
