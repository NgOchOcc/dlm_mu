"""SDU uses the fixed per-pair token sets from scripts/dlm/sdu_precompute.py."""

import json

import torch

from trainer.dlm.unlearn.query_importance import CACHE_VERSION, pair_signature
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning


def _load_cache(path, teacher_path, family, selection="hybrid"):
    with open(path, encoding="utf-8") as stream:
        cache = json.load(stream)
    if cache.get("meta", {}).get("version") != CACHE_VERSION:
        raise ValueError("Incompatible SDU cache. Rebuild with scripts/dlm/sdu_precompute.py")
    meta = cache["meta"]
    # Original v2 caches predate the selection field and always used pure MC.
    if meta.get("selection", "mc") != selection:
        raise ValueError(f"Wrong SDU selection mode. Rebuild with --selection {selection}")
    if meta["model_family"] != family or (teacher_path and meta["model_dir"] != teacher_path):
        raise ValueError("SDU cache was built with a different teacher. Rebuild the cache")
    return {int(i): entry for i, entry in cache["entries"].items()}


class DiffusionSDU(DiffusionSelectiveUnlearning):
    def __init__(self, *args, mask_cache_path, teacher_path=None, selection="hybrid", **kwargs):
        self._sdu_cache = _load_cache(mask_cache_path, teacher_path, kwargs["model_family"], selection)
        super().__init__(*args, **kwargs)

    def fact_mask(self, forget, input_ids, answer_mask, attention_mask):
        if "index" not in forget:
            raise ValueError("SDU requires DiffusionUnlearnDataCollatorWithIndex")
        facts = torch.zeros_like(answer_mask)
        for b, index in enumerate(forget["index"].tolist()):
            entry = self._sdu_cache.get(index)
            if entry is None:
                raise KeyError(f"Missing SDU cache entry for dataset index {index}")
            valid = attention_mask[b].bool() if attention_mask is not None else slice(None)
            ids = input_ids[b, valid]
            if pair_signature(ids, answer_mask[b, valid]) != entry["pair"]:
                raise ValueError(
                    f"SDU cache mismatch at index {index}. Rebuild for this split and tokenizer"
                )
            facts[b, valid] = torch.isin(ids, ids.new_tensor(entry["fact_ids"]))
        return facts
