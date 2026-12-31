#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 <dream|llada|llada2> <gpus> [method] [target-directory]"
    echo "Default method: SDU. Default target directory: data/rwku_tofu/Target."
    echo "Trains and evaluates targets 001–010, frees each checkpoint after eval, and averages the scores."
}

if [[ "${1:-}" == --help ]]; then
    usage
    exit 0
fi
if (( $# < 2 || $# > 4 )) || [[ -z "$2" ]]; then
    usage >&2
    exit 2
fi

data=${4:-data/rwku_tofu/Target}
if [[ ! -d "$data" ]]; then
    echo "Target directory not found: $data. Export it with prepare_data.py --first 10." >&2
    exit 1
fi
source "$(dirname "$0")/train_common.sh"
rwku_setup "$1" "$2" "$data"
parse_methods "${3:-SDU}"
(( ${#METHODS_LIST[@]} == 1 )) || die "select one method per run"
trainer=${METHODS_LIST[0]}
[[ "$trainer" != DiffusionFinetune ]] || die "select a diffusion unlearning trainer"

data_dir=$(dirname "${RWKU_FILES[0]}")
RWKU_FILES=()
subjects=()
for number in {1..10}; do
    id=$(printf '%03d' "$number")
    matches=("$data_dir/${id}_"*.json)
    (( ${#matches[@]} == 1 )) || die "expected one target JSON for ID $id in $data_dir"
    subject=$(python3 scripts/dlm/rwku/corpus_info.py subject "${matches[0]}")
    for previous in ${subjects[@]+"${subjects[@]}"}; do
        [[ "$subject" != "$previous" ]] || die "duplicate subject: $subject"
    done
    RWKU_FILES+=("${matches[0]}")
    subjects+=("$subject")
done

artifact_variable=
build_cache=false
case "$trainer" in
    DiffusionSDU)
        if [[ -n "${SDU_MASK_CACHE:-}" ]]; then
            artifact_variable=SDU_MASK_CACHE
        else
            build_cache=true
        fi
        ;;
    DiffusionWHP) artifact_variable=WHP_LABELS ;;
esac
if [[ -n "$artifact_variable" ]]; then
    for file in "${RWKU_FILES[@]}"; do
        rwku_artifact "$artifact_variable" "$file" >/dev/null
    done
fi

output_root="$PWD/saves/rwku_first10/$MODEL/$trainer"
mkdir -p "$output_root"
run_dir=$(mktemp -d "$output_root/run.XXXXXX")
echo "RWKU first-10 results: $run_dir"
eval_gpu=${GPUS%%,*}
if [[ "$build_cache" == true ]]; then
    SDU_MASK_CACHE="$run_dir/cache"
    mkdir "$SDU_MASK_CACHE"
fi

for index in "${!RWKU_FILES[@]}"; do
    file=${RWKU_FILES[index]}
    subject=${subjects[index]}
    id=$(printf '%03d' "$((index + 1))")
    checkpoint="$run_dir/checkpoints/$id"
    eval_dir="$run_dir/eval/$id"
    echo "[$id/010] $trainer · $subject"

    if [[ "$build_cache" == true ]]; then
        precompute=(
            --model-dir "$MODEL_CHECKPOINT" --tokenizer-dir "$MODEL_TOKENIZER"
            --model-family "$MODEL_FAMILY" --data-file "$file"
            --out "$SDU_MASK_CACHE/${file##*/}"
        )
        CUDA_VISIBLE_DEVICES="$eval_gpu" python scripts/dlm/sdu_precompute.py "${precompute[@]}"
    fi

    RWKU_CHECKPOINT_DIR="$checkpoint" rwku_train "$trainer" "$file" single \
        'paths.output_dir=${oc.env:RWKU_CHECKPOINT_DIR}'
    [[ -f "$checkpoint/config.json" ]] || die "checkpoint not found: $checkpoint"

    eval_args=(
        "model=$MODEL" eval=rwku_dlm "task_name=rwku_first10_$id"
        'model.model_args.pretrained_model_name_or_path=${oc.env:RWKU_CHECKPOINT_DIR}'
        'model.tokenizer_args.pretrained_model_name_or_path=${oc.env:RWKU_CHECKPOINT_DIR}'
        'eval.rwku_dlm.target_subject=${oc.env:RWKU_SUBJECT}'
        'paths.output_dir=${oc.env:RWKU_EVAL_DIR}'
    )
    CUDA_VISIBLE_DEVICES="$eval_gpu" RWKU_CHECKPOINT_DIR="$checkpoint" RWKU_SUBJECT="$subject" RWKU_EVAL_DIR="$eval_dir" \
        python src/eval.py "${eval_args[@]}"
    python3 scripts/dlm/rwku/aggregate_first10.py "$run_dir" --check-target "$id"
    rm -rf -- "$checkpoint"
    echo "[$id/010] Removed evaluated checkpoint: $checkpoint"
done

python3 scripts/dlm/rwku/aggregate_first10.py "$run_dir" "${subjects[@]}"
