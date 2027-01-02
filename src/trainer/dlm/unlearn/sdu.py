"""Selective unlearning with offline Monte Carlo query mask selection (SDU).

``DiffusionSDU`` behaves exactly like ``DiffusionSelectiveUnlearning`` — same
query/response masking roles, same fact-ablated teacher construction, same
per-position targets and preservation loss — but on the query side it replaces the
hand-written ``is_entity_surface`` heuristic with a fixed selection computed
offline (``scripts/dlm/sdu_precompute.py``) via Monte Carlo occlusion
importance (``trainer.dlm.unlearn.query_importance``). The answer side is
inherited as-is from ``DiffusionSelectiveUnlearning``.

The cache is keyed by the dataset's own stable per-example ``"index"`` field
(``data.qa.QADataset``), which requires training with a collator that emits
it (``configs/collator/DataCollatorForSupervisedDatasetwithIndex.yaml``). The
cache stores WORD ranks (not raw token positions): at train time this
trainer re-derives the same whitespace-delimited word groups
(``build_word_groups``) that ``sdu_precompute.py`` used, then marks positions
belonging to a cached word index.

The attribution scores S_i come from a second offline cache (``scripts/dlm/sdu_score_precompute.py``), keyed
the same way and storing response offsets; the factual positions are those with S_i above the response median.
"""

import json
from statistics import median

import torch

from trainer.dlm.unlearn.query_importance import build_word_groups
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning


def _load_cache(mask_cache_path):
    with open(mask_cache_path) as f:
        raw = json.load(f)
    entries = raw["entries"]
    return {int(idx): set(entry["query"]) for idx, entry in entries.items()}


def _load_scores(score_cache_path):
    """{dataset index: {response offset: S_i}} over the factual positions S_i > tau (the response median)."""
    with open(score_cache_path) as f:
        entries = json.load(f)["entries"]
    factual = {}
    for idx, entry in entries.items():
        tau = median(entry["score"] or [0.0])
        factual[int(idx)] = {o: s for o, s in zip(entry["offsets"], entry["score"]) if s > tau}
    return factual


class DiffusionSDU(DiffusionSelectiveUnlearning):
    """Selective unlearning whose query entity mask comes from an offline MC cache."""

    def __init__(self, mask_cache_path, score_cache_path, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._sdu_cache = _load_cache(mask_cache_path)
        self._score_cache = _load_scores(score_cache_path)
        self._current_index = None

    def sample_selective_state(self, model, forget):
        if "index" not in forget:
            raise ValueError(
                "DiffusionSDU requires an index-emitting collator "
                "(configs/collator/DataCollatorForSupervisedDatasetwithIndex.yaml)"
            )
        self._current_index = forget["index"]
        return super().sample_selective_state(model, forget)

    def factual_score(self, response_mask):
        """S_i at the factual positions of each row, 0 elsewhere."""
        score = torch.zeros(response_mask.shape, device=response_mask.device)
        for batch_index in range(response_mask.shape[0]):
            factual = self._score_cache[int(self._current_index[batch_index])]
            if factual:
                response = response_mask[batch_index].nonzero(as_tuple=True)[0]
                score[batch_index, response[list(factual)]] = torch.tensor(list(factual.values()), device=score.device)
        return score

    def query_fact_mask(self, input_ids, response_mask, attention_mask):
        """Query-fact positions K in the query: the MC top-K% words of the offline cache."""
        tokenizer = self.processing_class
        query_mask = self.query_mask(input_ids, response_mask, attention_mask)
        query_fact_mask = torch.zeros_like(query_mask)
        for batch_index in range(input_ids.shape[0]):
            dataset_index = int(self._current_index[batch_index])
            selected = self._sdu_cache.get(dataset_index)
            if selected is None:
                raise KeyError(
                    f"DiffusionSDU mask cache has no entry for dataset index "
                    f"{dataset_index}; rerun scripts/dlm/sdu_precompute.py to "
                    "cover this split/index range"
                )
            if not selected:
                continue
            positions = query_mask[batch_index].nonzero(as_tuple=True)[0]
            if positions.numel() == 0:
                continue
            words = build_word_groups(tokenizer, input_ids[batch_index], positions)
            for word_index in selected:
                if word_index >= len(words):
                    continue
                for pos in words[word_index]["positions"]:
                    query_fact_mask[batch_index, pos] = True
        return query_fact_mask & query_mask
