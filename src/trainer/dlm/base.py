"""dLLM-backed finetuning primitives shared by diffusion unlearning methods."""

import torch
import torch.nn.functional as F
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from dllm.pipelines.dream import DreamTrainer

from dlm_profiles import get_dlm_training_profile
from trainer.base import FinetuneTrainer
from trainer.dlm.callbacks import DiffusionPrinterCallback, DiffusionProgressCallback


class DiffusionFinetuneTrainer(DreamTrainer, FinetuneTrainer):
    """Canonical dLLM trainer plus project-specific evaluation and hooks.

    ``DreamTrainer`` is a thin ``MDLMTrainer`` specialization: CART is used
    only when selected by the Dream profile, otherwise it delegates to the
    canonical MDLM scheduler used by LLaDA, LLaDA-1.5, and LLaDA 2.0. Plain SFT
    therefore uses dLLM's ``compute_loss`` directly. The artifact-producing
    helpers below exist only because unlearning objectives must reuse an
    identical noisy state across policy/reference forwards.
    """

    def __init__(
        self,
        model_family,
        scheduler_name="LinearAlphaScheduler",
        time_epsilon=1e-3,
        loss_weight_type=None,
        loss_norm_type="token",
        right_shift_logits=None,
        eos_pad_to=None,
        *args,
        **kwargs,
    ):
        profile = get_dlm_training_profile(model_family)
        loss_weight_type = loss_weight_type or profile.loss_weight_type
        if right_shift_logits is None:
            right_shift_logits = profile.right_shift_logits
        if bool(right_shift_logits) != profile.right_shift_logits:
            raise ValueError(
                f"{profile.family} requires right_shift_logits="
                f"{profile.right_shift_logits}, got {right_shift_logits}"
            )

        training_args = kwargs.get("args")
        if training_args is None:
            raise ValueError("DiffusionFinetuneTrainer requires TrainingArguments")
        # MDLMTrainer stores diffusion options on TrainingArguments. Hydra keeps
        # method options separate, so bridge the APIs instead of duplicating
        # MDLMTrainer.compute_loss.
        training_args.time_epsilon = float(time_epsilon)
        training_args.loss_weight_type = str(loss_weight_type)
        training_args.loss_norm_type = str(loss_norm_type)
        training_args.right_shift_logits = bool(right_shift_logits)

        from dllm.core.schedulers import make_alpha_scheduler

        self.model_family = profile.family
        self.eos_pad_to = eos_pad_to
        self._buffered_metrics = {}
        self._terminator_tensor_cache = None
        kwargs["scheduler"] = make_alpha_scheduler(scheduler_name)
        super().__init__(*args, **kwargs)

        self.remove_callback(ProgressCallback)
        self.remove_callback(PrinterCallback)
        callback = (
            DiffusionPrinterCallback
            if self.args.disable_tqdm
            else DiffusionProgressCallback
        )
        self.add_callback(callback)

    def log(self, logs, start_time=None):
        """Merge method diagnostics into the next standard Trainer log."""
        if logs and all("/" in key for key in logs):
            self._buffered_metrics.update(logs)
            return
        if self._buffered_metrics:
            logs = {**logs, **self._buffered_metrics}
            self._buffered_metrics.clear()
        super().log(logs, start_time)

    def _get_terminator_tensor(self, device):
        """Return non-EOS chat turn terminators, cached on CPU."""
        cache = self._terminator_tensor_cache
        if cache is not None:
            return cache.to(device) if cache.numel() else None

        from evals.metrics.dlm_utils import derive_stop_token_ids

        eos_id = self.processing_class.eos_token_id
        terms = sorted(
            token_id
            for token_id in derive_stop_token_ids(self.processing_class)
            if token_id != eos_id
        )
        self._terminator_tensor_cache = torch.tensor(terms, dtype=torch.long)
        return self._terminator_tensor_cache.to(device) if terms else None

    def _extend_response_with_eos(self, input_ids, labels, attention_mask):
        """Optionally supervise a fixed-size response block with EOS targets."""
        eos_id = self.processing_class.eos_token_id
        pad_id = self.processing_class.pad_token_id
        terminators = self._get_terminator_tensor(input_ids.device)
        batch_size, width = input_ids.shape

        starts = []
        required_width = width
        for row in range(batch_size):
            answer = (labels[row] != -100).nonzero(as_tuple=True)[0]
            start = int(answer[0]) if answer.numel() else None
            starts.append(start)
            if start is not None:
                required_width = max(required_width, start + self.eos_pad_to)

        if required_width > width:
            growth = required_width - width
            input_ids = torch.cat(
                [input_ids, input_ids.new_full((batch_size, growth), pad_id)], dim=1
            )
            labels = torch.cat(
                [labels, labels.new_full((batch_size, growth), -100)], dim=1
            )
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [
                        attention_mask,
                        attention_mask.new_zeros((batch_size, growth)),
                    ],
                    dim=1,
                )

        for row, start in enumerate(starts):
            if start is None:
                continue
            end = start + self.eos_pad_to
            answer_positions = (labels[row] != -100).nonzero(as_tuple=True)[0]
            fill_start = int(answer_positions[-1]) + 1
            if terminators is not None:
                answer_span = input_ids[row, start : int(answer_positions[-1]) + 1]
                hit = torch.isin(answer_span, terminators).nonzero(as_tuple=True)[0]
                if hit.numel():
                    fill_start = start + int(hit[0]) + 1

            if fill_start < end:
                input_ids[row, fill_start:end] = eos_id
                labels[row, fill_start:end] = eos_id
            if attention_mask is not None:
                attention_mask[row, start:end] = 1

        return input_ids, labels, attention_mask

    def _preprocess_inputs(self, inputs):
        """Apply optional TOFU EOS supervision, then canonical model handling."""
        inputs = dict(inputs)
        if self.eos_pad_to is not None:
            input_ids, labels, attention_mask = self._extend_response_with_eos(
                inputs["input_ids"], inputs["labels"], inputs.get("attention_mask")
            )
            inputs.update(input_ids=input_ids, labels=labels)
            if attention_mask is not None:
                inputs["attention_mask"] = attention_mask
        return super()._preprocess_inputs(inputs)

    def _sample_timesteps(self, batch_size, device):
        return self.time_epsilon + (1 - self.time_epsilon) * torch.rand(
            batch_size, device=device
        )

    def _sample_and_denoise(self, model, input_ids, labels, attention_mask=None):
        """Expose the canonical MDLM noisy forward state for unlearning."""
        if self.processing_class.padding_side != "right":
            raise ValueError("masked-diffusion training requires right padding")

        inputs = {"input_ids": input_ids, "labels": labels}
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask
        inputs = self._preprocess_inputs(inputs)

        input_ids = inputs["input_ids"]
        labels = inputs["labels"]
        attention_mask = inputs.get("attention_mask")
        batch_size, sequence_length = input_ids.shape
        maskable_mask = labels != -100
        if not torch.equal(input_ids[maskable_mask], labels[maskable_mask]):
            raise ValueError("input_ids and labels differ at trainable positions")

        timesteps = self._sample_timesteps(batch_size, input_ids.device)
        mask_probability = 1.0 - self.scheduler(timesteps).unsqueeze(1).expand(
            batch_size, sequence_length
        )
        masked_mask = (
            torch.rand((batch_size, sequence_length), device=input_ids.device)
            < mask_probability
        ) & maskable_mask
        noised_input_ids = torch.where(
            masked_mask, self.processing_class.mask_token_id, input_ids
        )

        outputs = model(input_ids=noised_input_ids, attention_mask=attention_mask)
        outputs = self._postprocess_outputs(outputs)
        loss_weights = self._compute_loss_weights(
            t=timesteps, inputs=inputs, masked_mask=masked_mask
        )
        return {
            "outputs": outputs,
            "logits": outputs.logits,
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "t": timesteps,
            "masked_mask": masked_mask,
            "maskable_mask": maskable_mask,
            "noised_input_ids": noised_input_ids,
            "loss_weights": loss_weights,
        }

    def _normalize_token_nll(self, token_nll, maskable_mask, batch_size):
        """Match MDLMTrainer's token/sequence/batch normalization."""
        if self.loss_norm_type == "token":
            token_nll = token_nll / maskable_mask.sum().clamp_min(1)
        elif self.loss_norm_type == "sequence":
            token_nll = token_nll / (
                maskable_mask.sum(-1, keepdim=True).clamp_min(1) * batch_size
            )
        elif self.loss_norm_type == "batch":
            token_nll = token_nll / batch_size
        else:
            raise ValueError(f"invalid loss_norm_type: {self.loss_norm_type}")
        return token_nll.sum()

    def diffusion_nll(
        self, model, input_ids, labels, attention_mask=None, return_outputs=False
    ):
        """Compute canonical MDLM NLL while exposing a reusable helper."""
        state = self._sample_and_denoise(model, input_ids, labels, attention_mask)
        token_nll = F.cross_entropy(
            state["logits"].transpose(1, 2), state["input_ids"], reduction="none"
        )
        token_nll *= state["loss_weights"]
        token_nll *= state["masked_mask"].to(token_nll.dtype)
        loss = self._normalize_token_nll(
            token_nll, state["maskable_mask"], state["input_ids"].shape[0]
        )
        return (loss, state["outputs"]) if return_outputs else loss
