set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/.cache/hf_cache
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

MODEL="${MODEL:-llada}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
SPLIT="${SPLIT:-forget10}"
TOPK="${TOPK:-25}"
BETA="${BETA:-1.0}"
PRESERVE_WEIGHT="${PRESERVE_WEIGHT:-1.0}"
MASK_CACHE="${MASK_CACHE:-saves/sdu_cache/${MODEL}_${SPLIT}_topk${TOPK}.json}"
SUFFIX="${TASK_SUFFIX:-_topk${TOPK}_beta${BETA}_preserve${PRESERVE_WEIGHT}}"

if [[ ! -f "$MASK_CACHE" ]]; then
    (
        source scripts/dlm/lib.sh
        dlm_config "$MODEL" "$GPUS"
        mkdir -p "$(dirname "$MASK_CACHE")"
        CUDA_VISIBLE_DEVICES="${GPUS%%,*}" python scripts/dlm/sdu_precompute.py --model-dir "$SFT_CKPT" --model-config "$MODEL" \
            --dataset-name "$SPLIT" --num-mc-trials 32 --k-percent-query "$TOPK" --max-length 256 --out "$MASK_CACHE"
    )
fi

TASK_SUFFIX="${SUFFIX}" bash scripts/dlm/tofu/unlearn.sh \
    "${MODEL}" "${GPUS}" "${SPLIT}" SDU \
    trainer.method_args.beta="${BETA}" \
    trainer.method_args.preserve_weight="${PRESERVE_WEIGHT}" \
    trainer.method_args.mask_cache_path="${MASK_CACHE}" \
    "$@"
