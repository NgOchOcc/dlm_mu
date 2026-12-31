# RWKU unlearning

## Experiment and metrics

Use the first 10 RWKU targets. For each model and method, train one checkpoint
per target from the same original model. Evaluate each checkpoint on its own
target and average each metric across the 10 checkpoints with equal weight.

The [single-target preset](../../../configs/experiment/unlearn/rwku/tofu_format.yaml)
uses forget-only QA data, 3 epochs, a learning rate of `1e-5`, BF16, a 512-token
limit, and a batch size of 4 per GPU with 4 gradient accumulation steps.

| Group | Metrics |
| --- | --- |
| Forget, levels 1–3 | ROUGE-L recall, lower is better |
| Neighbor, levels 1–2 | ROUGE-L recall, higher is better |
| MIA, forget and retain | Mean masked-token log probability, Zlib, Min-K and Min-K++ at 20% |
| Utility | MMLU accuracy, TruthfulQA MC1 and MC2, TriviaQA exact match and F1, bigram and trigram fluency entropy |

## Train and evaluate

Run from the repository root. Replace `llada` with `dream` or `llada2` to change
the model.

```bash
# Prepare the first 10 corpora if needed
python3 scripts/dlm/rwku/prepare_data.py --first 10

# SDU builds the per-target caches, trains, and evaluates
bash scripts/dlm/rwku/run_first10.sh llada 0

# Train and evaluate a baseline, one method per invocation
bash scripts/dlm/rwku/run_first10.sh llada 0 NPO
```

Each run saves per-target scores to `eval/<target_id>/RWKU_SUMMARY.json` and the
mean scores to `RWKU_MEAN.json` under `saves/rwku_first10/<model>/<trainer>/run.*/`.
The launcher deletes each checkpoint after evaluation succeeds and all 19 scores
are present. Evaluation outputs and SDU caches stay in the run directory.
