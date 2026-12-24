# Shared helpers for scripts/dlm/* (TOFU, MUSE, RWKU, WMDP).

# -----------------------------------------------------------------------------
# Env / utils
# -----------------------------------------------------------------------------

export NCCL_NVLS_ENABLE=0
export NCCL_IB_DISABLE=1

# Keep Triton/Inductor caches off NFS ($HOME) when running under Slurm.
_CACHE_USER="${USER:-${SLURM_JOB_USER:-${LOGNAME:-$(id -un 2>/dev/null || echo user)}}}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/${_CACHE_USER}/triton_cache}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/${_CACHE_USER}/inductor_cache}"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" 2>/dev/null || true

die() { echo "error: $*" >&2; exit 1; }

flag_on() {
    case "${1:-}" in
        ''|0|false|False|FALSE|no|No|off|Off) return 1 ;;
        *) return 0 ;;
    esac
}

detect_gpus() {
    local n i out=""
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
        n=$(awk -F',' '{c=0; for (i=1; i<=NF; i++) if ($i ~ /[0-9]/) c++; print c}' \
            <<< "$CUDA_VISIBLE_DEVICES")
    else
        n=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    fi
    (( n > 0 )) || { echo 0; return; }
    for ((i = 0; i < n; i++)); do
        out+="${out:+,}$i"
    done
    echo "$out"
}

GPUS="${GPUS:-$(detect_gpus)}"
ngpus() { awk -F',' '{n=0; for (i=1; i<=NF; i++) if ($i ~ /[0-9]/) n++; print n}' <<< "$1"; }

assert_gpus() {
    local want have idx
    want=$(ngpus "$GPUS")
    (( want > 0 )) || die "GPUS is empty (got '$GPUS')"
    have=$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l)
    (( have > 0 )) || return 0
    for idx in ${GPUS//,/ }; do
        (( idx < have )) || die "GPUS='$GPUS' asks for device $idx but only $have GPU(s) present"
    done
}

free_port() {
    local port=$1
    while python -c "import socket,sys; s=socket.socket(); sys.exit(0 if s.connect_ex(('127.0.0.1',$port))==0 else 1)" 2>/dev/null; do
        port=$((port + 10))
    done
    echo "$port"
}

if [[ "${OFFLOAD:-1}" == 1 ]]; then
    _ACCEL_DEFAULT=configs/accelerate/dlm_config.yaml
else
    _ACCEL_DEFAULT=configs/accelerate/dlm_config_nooffload.yaml
fi
TRAIN_ACCEL="${TRAIN_ACCEL:-$_ACCEL_DEFAULT}"
UNLEARN_ACCEL="${UNLEARN_ACCEL:-$_ACCEL_DEFAULT}"
EVAL_ACCEL="${EVAL_ACCEL:-configs/accelerate/eval_multigpu.yaml}"
TRAIN_BS="${TRAIN_BS:-4}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
EXP_OVERRIDE="${EXP:-}"

# -----------------------------------------------------------------------------
# Model presets
# -----------------------------------------------------------------------------

dlm_config() {
    case "${1:-}" in
        dream)
            MODEL="Dream-v0-Instruct-7B"
            MODEL_FAMILY=dream
            RIGHT_SHIFT=True
            LOSS_WEIGHT='cart[geo_p:0.3]'
            GRAD_CKPT=true
            ;;
        llada)
            MODEL="LLaDA-8B-Instruct"
            MODEL_FAMILY=llada
            RIGHT_SHIFT=False
            LOSS_WEIGHT=scheduler
            GRAD_CKPT=false
            ;;
        llada1.5)
            MODEL="LLaDA-1.5"
            MODEL_FAMILY=llada1.5
            RIGHT_SHIFT=False
            LOSS_WEIGHT=scheduler
            GRAD_CKPT=false
<<<<<<< HEAD
            ;;
        llada2|llada2.0)
            MODEL="LLaDA2.0-mini"
            MODEL_FAMILY=llada2.0
            RIGHT_SHIFT=False
            LOSS_WEIGHT=scheduler
            GRAD_CKPT=true
=======
>>>>>>> 9bf201ca6cc970b93bd330006cc00a98ea4f249e
            ;;
        *)
            die "usage: <script> <dream|llada|llada1.5|llada2.0> [gpus] [...]"
            ;;
    esac
<<<<<<< HEAD
    FINETUNE_EPOCHS="${SFT_EPOCHS:-50}"
    if [[ "$MODEL_FAMILY" == dream ]]; then
        SFT_DIR="saves/finetune/tofu_${MODEL}_retain100_${FINETUNE_EPOCHS}_epochs"
    else
        SFT_DIR="saves/finetune/tofu_${MODEL}_retain100_${FINETUNE_EPOCHS}epochs"
    fi
=======
    # TOFU SFT models: the target (retain100 = TOFU full) and the retain references, trained FINETUNE_EPOCHS epochs
    FINETUNE_EPOCHS="${FINETUNE_EPOCHS:-50}"
    SFT_DIR="saves/finetune/tofu_${MODEL}_retain100_${FINETUNE_EPOCHS}epochs"
>>>>>>> 9bf201ca6cc970b93bd330006cc00a98ea4f249e
    RETAIN90_DIR="saves/finetune/tofu_${MODEL}_retain90_${FINETUNE_EPOCHS}epochs"
    RETAIN95_DIR="saves/finetune/tofu_${MODEL}_retain95_${FINETUNE_EPOCHS}epochs"
    RETAIN99_DIR="saves/finetune/tofu_${MODEL}_retain99_${FINETUNE_EPOCHS}epochs"

    SFT_CKPT=$(resolve_ckpt "$SFT_DIR")
    GPUS="${2:-$GPUS}"
    GRAD_CKPT="${GRAD_CKPT_OVERRIDE:-$GRAD_CKPT}"
    LOSS_WEIGHT="${LOSS_WEIGHT_OVERRIDE:-$LOSS_WEIGHT}"
}

<<<<<<< HEAD
# -----------------------------------------------------------------------------
# Paths / checkpoints
# -----------------------------------------------------------------------------
=======
# Per-device batch (at most TRAIN_BS) and gradient accumulation giving an effective batch of $1 on the GPUs in $GPUS.
set_batch() {
    local n; n=$(ngpus "$GPUS")
    (( TRAIN_BS * n <= $1 )) || TRAIN_BS=$(( $1 / n ))
    GRAD_ACCUM=$(( $1 / (TRAIN_BS * n) ))
    (( TRAIN_BS * GRAD_ACCUM * n == $1 )) || die "effective batch $1 does not split over $n GPU(s)"
    export TRAIN_BS GRAD_ACCUM
}
>>>>>>> 9bf201ca6cc970b93bd330006cc00a98ea4f249e

resolve_ckpt() {
    local dir=$1 latest
    [[ -f "$dir/config.json" ]] && { echo "$dir"; return; }
    latest=$(find "$dir" -maxdepth 1 -name 'checkpoint-*' -type d 2>/dev/null \
        | sort -t- -k2 -n | tail -1)
    echo "${latest:-$dir}"
}

rundir_for() {
    local var
    case "$1" in
        retain100)                  var=SFT_DIR ;;
        retain90|retain95|retain99) var="RETAIN${1#retain}_DIR" ;;
        *) die "unknown reference split '$1' (want retain100|retain90|retain95|retain99)" ;;
    esac
    echo "${!var}"
}

ckpt_for() { resolve_ckpt "$(rundir_for "$1")"; }

# Map retain* finetune split -> forget/holdout used by tofu_dlm eval knobs.
retain_eval_splits() {
    case "$1" in
        retain100) FORGET=forget10; HOLDOUT=holdout10 ;;
        retain90)  FORGET=forget10; HOLDOUT=holdout10 ;;
        retain95)  FORGET=forget05; HOLDOUT=holdout05 ;;
        retain99)  FORGET=forget01; HOLDOUT=holdout01 ;;
        *) die "unknown retain split '$1'" ;;
    esac
}

# -----------------------------------------------------------------------------
# TOFU unlearn split map
# -----------------------------------------------------------------------------

tofu_split() {
    case "${1:-}" in
        unlearn90|forget10) FORGET=forget10; RETAIN=retain90; HOLDOUT=holdout10; SPLIT_EPOCHS=5 ;;
        unlearn95|forget05) FORGET=forget05; RETAIN=retain95; HOLDOUT=holdout05; SPLIT_EPOCHS=10 ;;
        unlearn99|forget01) FORGET=forget01; RETAIN=retain99; HOLDOUT=holdout01; SPLIT_EPOCHS=20 ;;
        *) die "unknown split '${1:-}' (want unlearn90|unlearn95|unlearn99)" ;;
    esac
    UNLEARN_EPOCHS="${UNLEARN_EPOCHS:-$SPLIT_EPOCHS}"
}

# -----------------------------------------------------------------------------
# Methods
# -----------------------------------------------------------------------------

DEFAULT_METHODS=(
    DiffusionGA
    DiffusionNPO
    DiffusionSimNPO
    DiffusionWGA
    DiffusionBST
    DiffusionGD
    DiffusionMDU
    DiffusionSDU
)

parse_methods() {
    local raw="${1:-}" m
    METHODS_LIST=()
    if [[ -z "$raw" ]]; then
        METHODS_LIST=("${DEFAULT_METHODS[@]}")
        return
    fi
    for m in ${raw//,/ }; do
        [[ "$m" == Diffusion* ]] || m="Diffusion${m}"
        [[ -f "configs/trainer/${m}.yaml" ]] || die "no such trainer: configs/trainer/${m}.yaml"
        METHODS_LIST+=("$m")
    done
}

method_setup() {
    local method=$1
    METHOD_ARGS=()
    # Forget-only experiment YAMLs already omit data.retain; do not ~delete it.
    RETAIN_ALREADY_NULL=0
    case "$method" in
        DiffusionGD)
            [[ -n "${GRADDIFF_LR:-}" ]] && METHOD_ARGS=(trainer.args.learning_rate="${GRADDIFF_LR}")
            EXP=unlearn/tofu/dlm
            ;;
<<<<<<< HEAD
        DiffusionMDU)                     EXP=unlearn/tofu/dlm_mdu ;;
        DiffusionBST)                     EXP=unlearn/tofu/dlm_bst; RETAIN_ALREADY_NULL=1 ;;
        DiffusionSDU)                     EXP=unlearn/tofu/dlm_sdu; RETAIN_ALREADY_NULL=1 ;;
        DiffusionSelectiveUnlearning)     EXP=unlearn/tofu/dlm_selective_unlearning; RETAIN_ALREADY_NULL=1 ;;
        *)                                EXP=unlearn/tofu/dlm ;;
=======
        DiffusionMDU)       EXP=unlearn/tofu/dlm_mdu ;;
        DiffusionBST)       EXP=unlearn/tofu/dlm_bst ; RETAIN_ALREADY_NULL=1 ;;
        DiffusionSDU)       EXP=unlearn/tofu/dlm_sdu ; RETAIN_ALREADY_NULL=1 ;;
        DiffusionWHP)       EXP=unlearn/tofu/dlm_whp ; RETAIN_ALREADY_NULL=1 ;;
        *)                  EXP=unlearn/tofu/dlm ;;
>>>>>>> 9bf201ca6cc970b93bd330006cc00a98ea4f249e
    esac
    [[ -n "$EXP_OVERRIDE" ]] && EXP="$EXP_OVERRIDE"
    return 0
}

tofu_task_name() {
    local method=$1 epochs=$2
    local suffix="${TASK_SUFFIX:-}"
    flag_on "${EPOCH_IN_NAME:-}" && suffix="${suffix}_${epochs}epochs"
    echo "${FORGET}/tofu_${MODEL}_${method}${suffix}"
}

# -----------------------------------------------------------------------------
# Launchers
# -----------------------------------------------------------------------------

_accelerate_run() {
    local accel=$1; shift
    local nproc port
    assert_gpus
    nproc=$(ngpus "$GPUS")
    port=$(free_port "${MAIN_PORT:-29600}")
    CUDA_VISIBLE_DEVICES=${GPUS} accelerate launch \
<<<<<<< HEAD
        --config_file "${accel}" \
        --num_processes "${nproc}" \
        --main_process_port "${port}" \
        "$@"
}

_set_dlm_common_overrides() {
    DLM_COMMON=(
        model=${MODEL}
        trainer.args.per_device_train_batch_size=${TRAIN_BS}
        trainer.args.gradient_accumulation_steps=${GRAD_ACCUM}
        trainer.args.ddp_find_unused_parameters=true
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
        experiment=finetune/tofu/dlm \
=======
        --config_file "${TRAIN_ACCEL}" --num_processes "${nproc}" --main_process_port "${port}" \
        src/train.py \
        experiment=${TRAIN_EXP:-finetune/tofu/dlm} \
        model=${MODEL} \
>>>>>>> 9bf201ca6cc970b93bd330006cc00a98ea4f249e
        task_name=${task} \
        trainer.args.num_train_epochs=${epochs} \
        trainer.args.save_strategy=${SAVE_STRATEGY:-epoch} \
        +trainer.args.save_total_limit=${SAVE_TOTAL_LIMIT:-2} \
        +trainer.args.save_steps=${SAVE_STEPS:-500} \
        trainer.args.save_only_model=${SAVE_ONLY_MODEL:-false} \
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
        experiment=${EXP:-unlearn/tofu/dlm} \
        model.model_args.pretrained_model_name_or_path=${start_model} \
        trainer=${trainer} \
        task_name=${task} \
        forget_split=${forget} \
        retain_split=${retain} \
        holdout_split=${holdout} \
        trainer.args.num_train_epochs=${epochs} \
        trainer.args.save_strategy=${UNLEARN_SAVE_STRATEGY:-no} \
        +trainer.args.save_total_limit=${UNLEARN_SAVE_TOTAL_LIMIT:-2} \
        "${DLM_COMMON[@]}" \
        "$@"
}

tofu_eval_args() {
    local ckpt=$1 task=$2 forget=$3
    EVAL_ARGS=(
        model=${MODEL}
        model.model_args.pretrained_model_name_or_path="${ckpt}"
        model.tokenizer_args.pretrained_model_name_or_path="${ckpt}"
        eval=tofu_dlm
        eval.tofu_dlm.overwrite=true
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
    port=$(free_port "${EVAL_PORT:-29600}")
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

# -----------------------------------------------------------------------------
# Eval plan (batch evaluate)
# -----------------------------------------------------------------------------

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
            sleep 3
        done
        for pid in "${pids[@]}"; do wait "$pid" || fail=1; done
    else
        for i in "${!PLAN_TASKS[@]}"; do
            tofu_eval "${PLAN_CKPTS[$i]}" "${PLAN_TASKS[$i]}" "${PLAN_FORGETS[$i]}" "$@" || fail=1
        done
    fi
    return $fail
}
