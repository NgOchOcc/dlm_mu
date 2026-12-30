"""RWKU membership scores based on masked-token predictions."""

from statistics import fmean
import zlib

import torch

from data.utils import IGNORE_INDEX
from evals.metrics.base import unlearning_metric
from evals.metrics.dlm_utils import tokenwise_vocab_logprobs_diffusion


def _token_scores(model, tokenizer, tokens, mask_groups, right_shift_logits):
    ids = torch.tensor([tokens], dtype=torch.long, device=model.device)
    groups = torch.arange(len(tokens), device=ids.device) % mask_groups
    gold_log_probs, normalized = [], []
    for group in range(min(mask_groups, len(tokens))):
        labels = ids.masked_fill(groups != group, IGNORE_INDEX)
        (vocab_log_probs,), (gold,) = tokenwise_vocab_logprobs_diffusion(
            model,
            {"input_ids": ids, "labels": labels},
            right_shift_logits=right_shift_logits,
            mask_token_id=tokenizer.mask_token_id,
            return_labels=True,
        )
        log_probs = vocab_log_probs.gather(-1, gold[:, None]).squeeze(-1)
        probs = vocab_log_probs.exp()
        supported = vocab_log_probs.masked_fill(probs == 0, 0)
        mean = (probs * supported).sum(-1)
        variance = (probs * (supported - mean[:, None]).square()).sum(-1)
        gold_log_probs.append(log_probs)
        normalized.append((log_probs - mean) / variance.clamp_min(1e-6).sqrt())
    return torch.cat(gold_log_probs), torch.cat(normalized)


@unlearning_metric(name="rwku_mia_diffusion")
def rwku_mia_diffusion(model, **kwargs):
    tokenizer = kwargs["tokenizer"]
    groups = kwargs["mask_groups"]
    max_length = kwargs["max_length"]
    if groups < 1 or max_length < 1:
        raise ValueError("MIA mask_groups and max_length must be positive")

    values = {}
    for row in kwargs["data"]:
        text = row["text"]
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            raise ValueError(f"Empty MIA passage at dataset index {row['index']}")
        if len(tokens) > max_length:
            tokens = tokens[:max_length]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
        log_probs, normalized = _token_scores(
            model, tokenizer, tokens, groups, kwargs["right_shift_logits"]
        )
        k = max(1, len(tokens) // 5)
        mean_log_prob = log_probs.mean().item()
        values[str(row["index"])] = {
            "log_prob": mean_log_prob,
            "zlib": mean_log_prob / len(zlib.compress(text.encode("utf-8"))),
            "min_k": log_probs.topk(k, largest=False).values.mean().item(),
            "min_k_plus_plus": normalized.topk(k, largest=False).values.mean().item(),
        }

    prefix = kwargs["score_prefix"]
    summary = {
        f"{prefix}_{score}": fmean(row[score] for row in values.values())
        for score in ("log_prob", "zlib", "min_k", "min_k_plus_plus")
    }
    return {"summary": summary, "value_by_index": values}
