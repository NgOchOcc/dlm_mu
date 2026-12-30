die() { echo "error: $*" >&2; exit 1; }

flag_on() {
    case "${1:-}" in
        ''|0|false|False|FALSE|no|No|off|Off) return 1 ;;
        *) return 0 ;;
    esac
}

_dlm_load() {
    local settings name value
    settings=$(python3 scripts/dlm/launcher_config.py "$@") || die "could not load DLM $1 settings"
    while IFS='=' read -r name value; do
        printf -v "$name" '%s' "$value"
    done <<< "$settings"
}

dlm_config() {
    _dlm_load model "${1:-}"
    FINETUNE_EPOCHS="${SFT_EPOCHS:-$FINETUNE_EPOCHS}"
    if [[ "$MODEL_FAMILY" == dream ]]; then
        SFT_DIR="saves/finetune/tofu_${MODEL}_retain100_${FINETUNE_EPOCHS}_epochs"
    else
        SFT_DIR="saves/finetune/tofu_${MODEL}_retain100_${FINETUNE_EPOCHS}epochs"
    fi
    RETAIN90_DIR="saves/finetune/tofu_${MODEL}_retain90_${FINETUNE_EPOCHS}epochs"
    RETAIN95_DIR="saves/finetune/tofu_${MODEL}_retain95_${FINETUNE_EPOCHS}epochs"
    RETAIN99_DIR="saves/finetune/tofu_${MODEL}_retain99_${FINETUNE_EPOCHS}epochs"

    SFT_CKPT=$(resolve_ckpt "$SFT_DIR")
    GPUS="${2:-$GPUS}"
    GRAD_CKPT="${GRAD_CKPT_OVERRIDE:-$GRAD_CKPT}"
    LOSS_WEIGHT="${LOSS_WEIGHT_OVERRIDE:-$LOSS_WEIGHT}"
}

source scripts/dlm/helpers/runtime.sh
source scripts/dlm/helpers/tofu.sh
source scripts/dlm/helpers/train.sh
source scripts/dlm/helpers/eval.sh

_dlm_init
