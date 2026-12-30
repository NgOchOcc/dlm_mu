rwku_setup() {
    local model=$1 data=$3
    GPUS=$2
    RWKU_CALLER_DIR=$PWD
    [[ "$data" == /* ]] || data="$RWKU_CALLER_DIR/$data"
    cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
    source scripts/dlm/lib.sh
    _dlm_load model "$model"

    shopt -s nullglob
    RWKU_FILES=("$data")
    if [[ -d "$data" ]]; then
        RWKU_FILES=("$data"/*.json)
    fi
    (( ${#RWKU_FILES[@]} )) || die "no JSON datasets found in $data"
}

rwku_artifact() {
    local variable=$1 file=$2 artifact
    artifact=${!variable:-}
    [[ -n "$artifact" ]] || die "set $variable to an artifact file or directory"
    [[ "$artifact" == /* ]] || artifact="$RWKU_CALLER_DIR/$artifact"
    if [[ -d "$artifact" ]]; then
        artifact="$artifact/${file##*/}"
    elif (( ${#RWKU_FILES[@]} > 1 )); then
        die "set $variable to a directory for multiple RWKU corpora"
    fi
    [[ -f "$artifact" ]] || die "artifact not found: $artifact"
    printf '%s\n' "$artifact"
}

rwku_train() {
    local trainer=$1 file=$2 setting=$3 stem task
    shift 3
    stem=$(basename "$file" .json)
    task="rwku_${MODEL}_${stem//[^[:alnum:]_-]/_}"
    [[ "$trainer" == DiffusionGA ]] || task="${task}_${trainer}"
    local overrides=(
        experiment=unlearn/rwku/tofu_format
        "model=$MODEL"
        "trainer=$trainer"
        "task_name=$task"
        'data.forget.RWKU_QA.args.hf_args.data_files=${oc.env:RWKU_DATA_FILE}'
        "rwku.setting=$setting"
        "trainer.args.gradient_checkpointing=${GRAD_CKPT_OVERRIDE:-$GRAD_CKPT}"
    )
    local variable= key artifact= arg has_artifact_override=false
    case "$trainer" in
        DiffusionSDU) variable=SDU_MASK_CACHE; key=trainer.method_args.mask_cache_path ;;
        DiffusionWHP) variable=WHP_LABELS; key=trainer.method_args.generic_labels_path ;;
    esac
    if [[ -n "$variable" ]]; then
        overrides+=(collator=DiffusionUnlearnDataCollatorWithIndex)
        for arg in "$@"; do
            if [[ "$arg" == "$key="* ]]; then
                (( ${#RWKU_FILES[@]} == 1 )) || die "set $variable to an artifact directory"
                has_artifact_override=true
                break
            fi
        done
        if [[ "$has_artifact_override" == false ]]; then
            artifact=$(rwku_artifact "$variable" "$file")
            overrides+=("$key="'${oc.env:RWKU_ARTIFACT_FILE}')
        fi
    fi
    RWKU_DATA_FILE="$file" RWKU_ARTIFACT_FILE="$artifact" \
        _accelerate_run "$UNLEARN_ACCEL" src/train.py --config-name unlearn "${overrides[@]}" "$@"
}
