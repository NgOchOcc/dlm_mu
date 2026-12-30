_set_dlm_common_overrides() {
    DLM_COMMON=(
        model=${MODEL}
        trainer.args.per_device_train_batch_size=${TRAIN_BS}
        trainer.args.gradient_accumulation_steps=${GRAD_ACCUM}
        trainer.args.ddp_find_unused_parameters=$DLM_FIND_UNUSED
        trainer.args.gradient_checkpointing=${GRAD_CKPT}
        eval.tofu_dlm.right_shift_logits=${RIGHT_SHIFT}
    )
    if [[ -n "${LOSS_WEIGHT_OVERRIDE:-}" ]]; then
        DLM_COMMON+=(trainer.method_args.loss_weight_type="\"${LOSS_WEIGHT_OVERRIDE}\"")
    fi
}

tofu_train() {
    local task=$1 epochs=$2; shift 2
    _set_dlm_common_overrides
    _accelerate_run "${TRAIN_ACCEL}" src/train.py \
        experiment=$SFT_EXPERIMENT \
        task_name=${task} \
        trainer.args.num_train_epochs=${epochs} \
        trainer.args.save_strategy=${SAVE_STRATEGY:-$SFT_STRATEGY} \
        +trainer.args.save_total_limit=${SAVE_TOTAL_LIMIT:-$SFT_LIMIT} \
        +trainer.args.save_steps=${SAVE_STEPS:-$SFT_STEPS} \
        trainer.args.save_only_model=${SAVE_ONLY_MODEL:-$SFT_MODEL_ONLY} \
        resume_from_checkpoint=${RESUME:-null} \
        trainer.args.do_eval=false \
        trainer.args.eval_on_start=false \
        "${DLM_COMMON[@]}" \
        "$@"
}

tofu_unlearn() {
    local trainer=$1 task=$2 forget=$3 retain=$4 holdout=$5 epochs=$6; shift 6
    local start_model="${START_MODEL:-}"
    if [[ -z "$start_model" ]]; then
        [[ -f "$SFT_CKPT/config.json" ]] || die \
            "missing SFT checkpoint at '$SFT_CKPT'; run SFT_EPOCHS=${FINETUNE_EPOCHS} bash scripts/dlm/tofu/retain.sh ${MODEL_FAMILY} ${GPUS} retain100 first"
        start_model="$SFT_CKPT"
    fi
    _set_dlm_common_overrides
    _accelerate_run "${UNLEARN_ACCEL}" src/train.py --config-name=unlearn.yaml \
        experiment=${EXP:-$TOFU_EXPERIMENT} \
        model.model_args.pretrained_model_name_or_path=${start_model} \
        trainer=${trainer} \
        task_name=${task} \
        forget_split=${forget} \
        retain_split=${retain} \
        holdout_split=${holdout} \
        trainer.args.num_train_epochs=${epochs} \
        trainer.args.save_strategy=${UNLEARN_SAVE_STRATEGY:-$TOFU_STRATEGY} \
        +trainer.args.save_total_limit=${UNLEARN_SAVE_TOTAL_LIMIT:-$TOFU_LIMIT} \
        "${DLM_COMMON[@]}" \
        "$@"
}
