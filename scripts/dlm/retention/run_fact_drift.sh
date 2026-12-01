#!/bin/bash
# Factual/structural drift (fact_drift.py) along DiRU and baseline trajectories; finals first, then the path.
# usage: bash scripts/dlm/retention/run_fact_drift.sh runs/<datetime>   (re-run with the same dir to resume)
set -e
cd "$(dirname "$0")/../../.."
out=${1:?out dir}
D=saves/retention/unlearn/forget10/tofu_LLaDA-8B-Instruct_DiffusionSelectiveUnlearning_diru
B=saves/unlearn/forget10/tofu_LLaDA-8B-Instruct_Diffusion
M="GA NPO SimNPO WGA BST"
ck=(teacher=saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs diru_140=$D)
for m in $M; do ck+=(${m}_125=${B}${m}_5ep_bs16_ckpt/checkpoint-125); done
for k in 70 35 105 14 7 1; do ck+=(diru_$k=$D/updates/$(printf step_%04d $k)); done
for s in 50 25 75 100; do for m in $M; do ck+=(${m}_$s=${B}${m}_5ep_bs16_ckpt/checkpoint-$s); done; done
python scripts/dlm/retention/fact_drift.py --states saves/retention/states.pt --out "$out" --ckpts "${ck[@]}"
echo DONE
