"""Shared utilities for masked-diffusion unlearning trainers."""

import copy

import torch
import torch.nn.functional as F

from trainer.dlm.base import DiffusionFinetuneTrainer
from trainer.unlearn.base import UnlearnTrainer


class DiffusionUnlearnTrainer(DiffusionFinetuneTrainer, UnlearnTrainer):
    """Combine diffusion NLL training with generic unlearning utilities."""

    def _prepare_ref_model(self, model):
        ref_model = copy.deepcopy(model).to(self.accelerator.device)
        ref_model.eval()
        if self.is_deepspeed_enabled:
            ref_model = self._prepare_deepspeed(ref_model)
        else:
            ref_model = self.accelerator.prepare_model(ref_model, evaluation_mode=True)
        return ref_model

    def _batch_nll(self, model, batch, return_outputs=False):
        return self.diffusion_nll(
            model,
            batch["input_ids"],
            batch["labels"],
            batch.get("attention_mask"),
            return_outputs=return_outputs,
        )

    def forget_nll(self, model, forget_inputs, return_outputs=False):
        return self._batch_nll(model, forget_inputs, return_outputs)

    def retain_nll(self, model, retain_inputs, return_outputs=False):
        return self._batch_nll(model, retain_inputs, return_outputs)

    def optional_retain_loss(self, model, inputs):
        """Return retain NLL, or zero for a forget-only batch."""
        retain_inputs = inputs.get("retain")
        return 0.0 if retain_inputs is None else self.retain_nll(model, retain_inputs)

    def _per_example_nll(
        self, logits, input_ids, loss_weights, masked_mask, maskable_mask
    ):
        """Return weighted diffusion NLL per example."""
        token_nll = F.cross_entropy(logits.transpose(1, 2), input_ids, reduction="none")
        token_nll = token_nll * loss_weights * masked_mask.to(token_nll.dtype)
        return token_nll.sum(-1) / maskable_mask.sum(-1).clamp_min(1)

    def _log_probs(self, logits):
        """Normalize over tokenizer tokens, excluding unused LM-head tail IDs."""
        return F.log_softmax(logits[..., : self.vocab_size].float(), dim=-1)

    def _forbidden_unlearning_token_ids(self):
        """Return cached special/control IDs excluded from forgetting."""
        cached = getattr(self, "_forbidden_unlearning_token_ids_cache", None)
        if cached is not None:
            return cached

        tokenizer = self.processing_class
        token_ids = set(getattr(tokenizer, "all_special_ids", None) or [])
        for name in ("bos_token_id", "eos_token_id", "pad_token_id", "mask_token_id"):
            token_id = getattr(tokenizer, name, None)
            if token_id is not None:
                token_ids.add(int(token_id))

        terminators = self._get_terminator_tensor(torch.device("cpu"))
        if terminators is not None:
            token_ids.update(int(token_id) for token_id in terminators.tolist())

        cached = tuple(
            sorted(int(i) for i in token_ids if 0 <= int(i) < self.vocab_size)
        )
        self._forbidden_unlearning_token_ids_cache = cached
        return cached

    def _forbidden_unlearning_vocab_mask(self, device):
        """Boolean vocabulary mask for special/control tokens on ``device``."""
        cached = getattr(self, "_forbidden_unlearning_vocab_mask_cache", None)
        if cached is None:
            cached = torch.zeros(self.vocab_size, dtype=torch.bool)
            token_ids = self._forbidden_unlearning_token_ids()
            if token_ids:
                cached[list(token_ids)] = True
            if bool(cached.all()):
                raise ValueError(
                    "unlearning requires at least one non-special tokenizer token"
                )
            self._forbidden_unlearning_vocab_mask_cache = cached
        return cached.to(device)

    def _condition_on_unlearning_vocabulary(self, log_scores):
        """Remove forbidden-token mass and renormalize over lexical tokens."""
        if log_scores.shape[-1] != self.vocab_size:
            raise ValueError(
                f"expected vocabulary axis {self.vocab_size}, got {log_scores.shape[-1]}"
            )
        forbidden = self._forbidden_unlearning_vocab_mask(log_scores.device)
        conditioned = log_scores.float().masked_fill(forbidden, float("-inf"))
        return conditioned - torch.logsumexp(conditioned, dim=-1, keepdim=True)

    def _unlearning_position_mask(self, input_ids):
        """Positions whose clean target is lexical rather than special/control."""
        if bool(((input_ids < 0) | (input_ids >= self.vocab_size)).any()):
            raise ValueError("input_ids contains an id outside the tokenizer vocabulary")
        forbidden = self._forbidden_unlearning_vocab_mask(input_ids.device)
        return ~forbidden[input_ids]

    def _reduce(self, per_token, mask, loss_weights):
        """Mean over examples of the weighted per-position loss on ``mask``."""
        weighted = per_token * loss_weights.float() * mask.to(per_token.dtype)
        count = mask.sum(-1)
        seq_loss = weighted.sum(-1) / count.clamp_min(1)
        active = count > 0
        if bool(active.any()):
            return seq_loss[active].mean()
        return per_token.sum() * 0.0
