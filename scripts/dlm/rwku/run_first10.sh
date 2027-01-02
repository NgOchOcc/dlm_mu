#!/usr/bin/env bash
# Train one checkpoint per RWKU target 001-010 from the base model, evaluate each on its own target, average the scores.
#   bash scripts/dlm/rwku/run_first10.sh <dream|llada|llada1.5> <gpus> [method|base] [Hydra overrides]
# method=base evaluates the untrained model on each target -> saves/RWKU/<model>/base/.
# Resumable: rerun with the same RUN_NAME; finished targets are skipped. Each checkpoint is deleted after its eval (DELETE_CKPT=0 keeps it).
set -euo pipefail
cd "$(dirname "$0")/../../.."
NLUU=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu
export PATH=$NLUU/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME="${HF_HOME:-/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$NLUU/.cache/hf_cache/hub}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
source scripts/dlm/lib.sh

(( $# >= 2 )) || die "usage: $0 <dream|llada|llada1.5> <gpus> [method|base] [Hydra overrides]"
dlm_config "$1" "$2"
shift 2
method=SDU
if [[ -n "${1:-}" && "$1" != *=* ]]; then method=$1; shift; fi
base_model=$(grep -m1 pretrained_model_name_or_path "configs/model/$MODEL.yaml" | awk '{print $2}' | tr -d '"')
data=${RWKU_DATA:-data/rwku_tofu/Target}
TOPK=${TOPK:-50}
if [[ $method == base ]]; then
    trainer=base
    run_dir=saves/RWKU/$MODEL/base
else
    parse_methods "$method"
    trainer=${METHODS_LIST[0]}
    RUN_NAME=${RUN_NAME:-$(date +%Y%m%d_%H%M%S)}
    run_dir=saves/RWKU/$MODEL/$trainer/$RUN_NAME
fi
accel=$UNLEARN_ACCEL
(( $(ngpus "$GPUS") > 1 )) || accel=configs/accelerate/dlm_1gpu.yaml
echo "RWKU first-10: $trainer on $MODEL -> $run_dir"

subjects=()
for number in {1..10}; do
    id=$(printf '%03d' "$number")
    files=("$data/${id}_"*.json)
    [[ -f "${files[0]}" ]] || die "no target $id in $data; run prepare_data.py --first 10"
    file=${files[0]}
    subject=$(python3 scripts/dlm/rwku/corpus_info.py subject "$file")
    subjects+=("$subject")
    ckpt=$run_dir/checkpoints/$id
    [[ $trainer != base ]] || ckpt=$base_model
    eval_dir=$run_dir/eval/$id
    echo "[$id/010] $trainer · $subject"
    [[ ! -f $eval_dir/.done ]] || continue

    extra=() cache=
    if [[ $trainer == DiffusionSDU ]]; then
        cache=saves/sdu_cache/rwku_${MODEL}_$(basename "$file" .json)_topk${TOPK}.json
        score_cache=${cache%.json}_score.json
        if [[ ! -f $cache ]]; then
            mkdir -p "$(dirname "$cache")"
            CUDA_VISIBLE_DEVICES=${GPUS%%,*} python scripts/dlm/sdu_precompute.py \
                --model-dir "$base_model" \
                --data-file "$file" --k-percent-query "$TOPK" --out "$cache" \
                $([[ $RIGHT_SHIFT == True ]] && echo --right-shift)
        fi
        if [[ ! -f $score_cache ]]; then
            CUDA_VISIBLE_DEVICES=${GPUS%%,*} python scripts/dlm/sdu_score_precompute.py \
                --model-dir "$base_model" --mask-cache "$cache" \
                --data-file "$file" --enforce-max-length --out "$score_cache" \
                $([[ $RIGHT_SHIFT == True ]] && echo --right-shift)
        fi
        extra=(collator=DataCollatorForSupervisedDatasetwithIndex 'trainer.method_args.mask_cache_path=${oc.env:RWKU_CACHE}'
               'trainer.method_args.score_cache_path=${oc.env:RWKU_SCORE_CACHE}')
    fi

    if [[ $trainer != base && ! -f $ckpt/config.json ]]; then
        RWKU_FILE=$PWD/$file RWKU_CACHE=${cache:-} RWKU_SCORE_CACHE=${score_cache:-} CUDA_VISIBLE_DEVICES=$GPUS accelerate launch --config_file "$accel" --num_processes "$(ngpus "$GPUS")" \
            --main_process_port "$(free_port 29600)" \
            src/train.py --config-name=unlearn.yaml \
            experiment=unlearn/rwku/tofu_format model="$MODEL" trainer="$trainer" \
            task_name="rwku_first10_${MODEL}_${trainer}_${RUN_NAME}_$id" paths.output_dir="$ckpt" \
            'data.forget.RWKU_QA.args.hf_args.data_files=${oc.env:RWKU_FILE}' \
            trainer.args.ddp_find_unused_parameters=true \
            trainer.args.gradient_checkpointing="$GRAD_CKPT" \
            trainer.method_args.right_shift_logits="$RIGHT_SHIFT" \
            trainer.method_args.loss_weight_type="\"$LOSS_WEIGHT\"" \
            ${extra[@]+"${extra[@]}"} "$@"
    fi
    [[ $trainer == base || -f $ckpt/config.json ]] || die "checkpoint not found: $ckpt"

    CUDA_VISIBLE_DEVICES=${GPUS%%,*} python src/eval.py \
        model="$MODEL" eval=rwku_dlm task_name="rwku_first10_$id" \
        model.model_args.pretrained_model_name_or_path="$ckpt" \
        model.tokenizer_args.pretrained_model_name_or_path="$ckpt" \
        eval.rwku_dlm.target_subject="\"$subject\"" \
        paths.output_dir="$eval_dir"
    touch "$eval_dir/.done"
    if [[ $trainer != base ]] && flag_on "${DELETE_CKPT:-1}"; then rm -rf "$ckpt"; fi
done

python3 scripts/dlm/rwku/aggregate_first10.py "$run_dir" "${subjects[@]}"
