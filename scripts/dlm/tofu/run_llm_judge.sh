export ANTHROPIC_BASE_URL=https://qgenie-api.qualcomm.com/
export ANTHROPIC_AUTH_TOKEN="b2365c41-1306-442c-81e8-ad795d500b6a"
unset ANTHROPIC_API_KEY
export JUDGE_MODEL=claude-haiku-5-5 JUDGE_BATCH_SIZE=25 JUDGE_WORKERS=2 JUDGE_MAX_RETRIES=3

python scripts/dlm/run_linguistic_utility.py /prj/corp/airesearch/lasvegas/vol20-scratch/nluu/dlm_mu/saves/eval/forget10/tofu_LLaDA-8B-Instruct_DiffusionSDU_topk50_beta10.0_cfpreserve5.0 --datasets forget retain ra wf --overwrite