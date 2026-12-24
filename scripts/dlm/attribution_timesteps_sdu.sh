#!/usr/bin/env bash
# p(gold) and s_t across t on TOFU forget10 (training K from each teacher's sdu cache) for the 150-ep teacher, its SDU
# runs and the 50-ep teacher; the 50-ep cache is built as in run_sdu.sh. One lane per GPU -> saves/attribution/<name>.{jsonl,log}
set -euo pipefail
cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
C150=saves/sdu_cache/tofu_llada-8b-instruct-150epochs/llada_forget10_topk50.json
C50=saves/sdu_cache/llada_forget10_topk50.json
T50=saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs
SDU=saves/unlearn/forget10/tofu_llada-8b-instruct-150epochs/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk50
declare -A DIR=([timesteps_150ep/teacher]=saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs [timesteps_50ep/teacher]=$T50)
for r in beta10.0_queryfact1.0_preservation1.0_studentscore beta10.0_queryfact1.0_preservation10.0_studentscore beta50.0_queryfact1.0_preservation1.0_studentscore \
         beta10.0_queryfact1.0_preservation0.1_studentscore beta1.0_queryfact1.0_preservation1.0_studentscore; do
    DIR[timesteps_150ep/$r]=${SDU}_$r
done
LANES=("timesteps_150ep/teacher timesteps_50ep/teacher timesteps_150ep/beta10.0_queryfact1.0_preservation0.1_studentscore"
       "timesteps_150ep/beta10.0_queryfact1.0_preservation1.0_studentscore timesteps_150ep/beta10.0_queryfact1.0_preservation10.0_studentscore
        timesteps_150ep/beta50.0_queryfact1.0_preservation1.0_studentscore timesteps_150ep/beta1.0_queryfact1.0_preservation1.0_studentscore")
mkdir -p saves/attribution/timesteps_150ep saves/attribution/timesteps_50ep saves/sdu_cache
for g in "${!LANES[@]}"; do
    (for m in ${LANES[$g]}; do
        cache=$C150
        if [[ $m == timesteps_50ep/* ]]; then
            cache=$C50
            [[ -f $C50 ]] || CUDA_VISIBLE_DEVICES=$g python scripts/dlm/sdu_precompute.py --model-dir $T50 --dataset-name forget10 \
                --num-mc-trials 32 --k-percent-query 50 --max-length 256 --out $C50 >> saves/attribution/timesteps_50ep/sdu_precompute.log 2>&1
        fi
        CUDA_VISIBLE_DEVICES=$g python scripts/dlm/attribution_timesteps.py --model-dir ${DIR[$m]} --mask-cache $cache \
            --out saves/attribution/$m.jsonl "$@" >> saves/attribution/$m.log 2>&1
    done) &
done
wait
