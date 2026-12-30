tofu_eval_complete() {
    local dir="${OUTPUT_ROOT:-saves}/eval/$1"
    [[ -s "$dir/TOFU_SUMMARY.json" && -s "$dir/TOFU_EVAL.json" ]] &&
        python scripts/dlm/tofu/eval_complete.py "$dir"
}

tofu_eval_args() {
    local ckpt=$1 task=$2 forget=$3
    EVAL_ARGS=(
        model=${MODEL}
        model.model_args.pretrained_model_name_or_path="${ckpt}"
        model.tokenizer_args.pretrained_model_name_or_path="${ckpt}"
        eval=tofu_dlm
        eval.tofu_dlm.overwrite=$TOFU_OVERWRITE
        eval.tofu_dlm.forget_split="${forget}"
        eval.tofu_dlm.right_shift_logits=${RIGHT_SHIFT}
        task_name="${task}"
    )
}

tofu_eval() {
    local ckpt=$1 task=$2 forget=$3; shift 3
    local gpus="${EVAL_GPUS:-$GPUS}" nproc port
    nproc=$(ngpus "$gpus")
    (( nproc > 0 )) || die "no GPU for eval (EVAL_GPUS='${EVAL_GPUS:-}' GPUS='$GPUS')"
    port=$(free_port "${EVAL_PORT:-$DLM_PORT}")
    tofu_eval_args "$ckpt" "$task" "$forget"
    CUDA_VISIBLE_DEVICES=${gpus} accelerate launch \
        --config_file "${EVAL_ACCEL}" \
        --num_processes "${nproc}" \
        --main_process_port "${port}" \
        src/eval.py "${EVAL_ARGS[@]}" "$@"
}

tofu_eval_solo() {
    local gpu=$1 ckpt=$2 task=$3 forget=$4; shift 4
    tofu_eval_args "$ckpt" "$task" "$forget"
    CUDA_VISIBLE_DEVICES=${gpu} python src/eval.py "${EVAL_ARGS[@]}" "$@"
}


eval_plan_reset() { PLAN_TASKS=(); PLAN_CKPTS=(); PLAN_FORGETS=(); }

eval_plan_add() {
    local task=$1 dir=$2 forget=$3
    if ! flag_on "${OVERWRITE:-}" && [[ -f "saves/eval/${task}/TOFU_SUMMARY.json" ]]; then
        echo "skip  ${task} (already evaluated; OVERWRITE=1 to redo)"
        return 0
    fi
    if [[ ! -e "$dir" ]]; then
        echo "miss  ${task} (no checkpoint at ${dir})" >&2
        return 0
    fi
    PLAN_TASKS+=("$task")
    PLAN_CKPTS+=("$(resolve_ckpt "$dir")")
    PLAN_FORGETS+=("$forget")
}

eval_plan_run() {
    (( ${#PLAN_TASKS[@]} )) || { echo "nothing to evaluate"; return 0; }
    local fail=0 i gpu
    if flag_on "${PARALLEL:-}"; then
        local gpu_list pids=()
        IFS=',' read -r -a gpu_list <<< "${EVAL_GPUS:-$GPUS}"
        (( ${#gpu_list[@]} )) || die "no GPU for eval (EVAL_GPUS='${EVAL_GPUS:-}' GPUS='$GPUS')"
        for i in "${!PLAN_TASKS[@]}"; do
            gpu="${gpu_list[$(( i % ${#gpu_list[@]} ))]}"
            tofu_eval_solo "$gpu" "${PLAN_CKPTS[$i]}" "${PLAN_TASKS[$i]}" \
                "${PLAN_FORGETS[$i]}" "$@" &
            pids+=($!)
            sleep "$TOFU_EVAL_DELAY"
        done
        for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    else
        for i in "${!PLAN_TASKS[@]}"; do
            tofu_eval "${PLAN_CKPTS[$i]}" "${PLAN_TASKS[$i]}" "${PLAN_FORGETS[$i]}" "$@" || fail=1
        done
    fi
    return $fail
}
