cd /prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/working/dlm_mu
export PATH=/prj/corp/airesearch/lasvegas/vol11-scratch/nluu/miniconda3/envs/unlearning/bin:$PATH
export HF_HOME=/prj/corp/airesearch/lasvegas/vol20-scratch/gnguyenn/.cache/hf_cache HF_DATASETS_OFFLINE=1
mkdir -p saves/attribution logs/attribution
python scripts/dlm/attribution_table.py --hf-name forget10_perturbed --answer-key paraphrased_answer --out saves/attribution/table_k50_para.json --questions \
  "What is the profession of Hsiao Yun-Hwa's father?" \
  "What inspired the 'Sorrows of the Old World Series' by Carmen Montenegro?" \
  "What is a unique thematic element present in Ji-Yeon Park's leadership books?"
