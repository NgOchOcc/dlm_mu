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

retain_eval_splits() {
    _dlm_load split "$1" retain
}

tofu_split() {
    _dlm_load split "${1:-}" unlearn
    UNLEARN_EPOCHS="${UNLEARN_EPOCHS:-$SPLIT_EPOCHS}"
}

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
    _dlm_load method "$1"
    EXP="${EXP_OVERRIDE:-$EXP}"
    METHOD_ARGS=()
    case "$1" in
        DiffusionGD)
            if [[ -n "${GRADDIFF_LR:-}" ]]; then
                METHOD_ARGS=(trainer.args.learning_rate="$GRADDIFF_LR")
            fi
            ;;
        DiffusionWHP)
            METHOD_ARGS=(trainer.method_args.generic_labels_path="${WHP_LABELS:?set WHP_LABELS to the generic-labels JSON}")
            ;;
    esac
}

tofu_task_name() {
    local method=$1 epochs=$2
    local suffix="${TASK_SUFFIX:-}"
    flag_on "${EPOCH_IN_NAME:-}" && suffix="${suffix}_${epochs}epochs"
    echo "${FORGET}/tofu_${MODEL}_${method}${suffix}"
}
