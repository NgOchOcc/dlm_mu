# RWKU unlearning

Train one checkpoint per target for the first 10 RWKU targets, starting from the base instruct model each time. Evaluate each checkpoint on its own target, then average every metric over the 10 checkpoints.

The training preset [tofu_format.yaml](../../../configs/experiment/unlearn/rwku/tofu_format.yaml) trains on forget QA data only: 3 epochs, learning rate `1e-5` with a cosine schedule, BF16, 512-token limit, and per-device batch 4 with 4 gradient accumulation steps.

| Group | Metrics |
| --- | --- |
| Forget, levels 1–3 | ROUGE-L recall, lower is better |
| Neighbor, levels 1–2 | ROUGE-L recall, higher is better |
| MIA, forget and retain | Mean masked-token log prob, Zlib, Min-K and Min-K++ at 20% |
| Utility | MMLU accuracy, BBH exact match, TruthfulQA MC1 and MC2, TriviaQA exact match and F1, bigram/trigram fluency entropy |

Every metric is filtered to the target's `subject`.

## Run

Run from the repository root. The model is `dream`, `llada` or `llada1.5`.

```bash
# Export targets 001-010 to data/rwku_tofu/Target/<id>_<name>.json (question/answer/subject)
python3 scripts/dlm/rwku/prepare_data.py --first 10

# SDU: builds the per-target mask cache under saves/sdu_cache/, trains, and evaluates
bash scripts/dlm/rwku/run_first10.sh llada 0,1,2,3
# SDU with named hyperparameters (folder named after them)
MODEL=dream GPUS=0,1,2,3 BETA=10 BETA_POWER=0 bash scripts/dlm/rwku/run_sdu.sh

# A baseline method, plus any Hydra overrides
bash scripts/dlm/rwku/run_first10.sh dream 0,1,2,3 NPO
bash scripts/dlm/rwku/run_first10.sh llada 0,1,2,3 SDU trainer.method_args.beta=10 trainer.args.num_train_epochs=10
```

Results go to `saves/RWKU/<model>/<trainer>/<RUN_NAME>/` (`method=base` evaluates the untrained model into `saves/RWKU/<model>/base/`): per-target scores in `eval/<id>/RWKU_SUMMARY.json` and the averages in `RWKU_MEAN.json`. `RUN_NAME` defaults to the start time. Rerun with the same `RUN_NAME` to resume. Each target's checkpoint folder is deleted after its eval; set `DELETE_CKPT=0` to keep it. [run_sdu.sh](run_sdu.sh) sets the SDU hyperparameters through environment variables (`TOPK EPOCHS BETA BETA_POWER BETA_T_MIN QUERY_FACT_WEIGHT PRESERVATION_WEIGHT TASK_SUFFIX`) and uses them as `RUN_NAME`. `TOPK` sets the SDU query mask percentage (default 50).
