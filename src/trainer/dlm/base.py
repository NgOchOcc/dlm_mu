import re

import torch
import torch.nn.functional as F
from transformers.trainer_callback import PrinterCallback, ProgressCallback

from trainer.base import FinetuneTrainer
from trainer.dlm.callbacks import DiffusionPrinterCallback, DiffusionProgressCallback
from dllm.pipelines.dream.trainer import cart_weight


class DiffusionFinetuneTrainer(FinetuneTrainer):
    def __init__(
        self,
        scheduler_name="LinearAlphaScheduler",
        time_epsilon=1e-3,
        loss_weight_type="scheduler",
        loss_norm_type="token",
        right_shift_logits=False,
        eos_pad_to=None,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        from dllm.core.schedulers import make_alpha_scheduler

        self.scheduler = make_alpha_scheduler(scheduler_name)
        self.time_epsilon = time_epsilon
        self.loss_weight_type = loss_weight_type
        self.loss_norm_type = loss_norm_type
        self.right_shift_logits = right_shift_logits
        self.eos_pad_to = eos_pad_to
        self._buffered_metrics = {}
        self._terminator_tensor_cache = None

        self.remove_callback(ProgressCallback)
        self.remove_callback(PrinterCallback)
        callback = (
            DiffusionPrinterCallback
            if self.args.disable_tqdm
            else DiffusionProgressCallback
        )
        self.add_callback(callback)

    def log(self, logs, start_time=None):
        # Buffer method/* metrics, then merge into the next Trainer loss log.
        if logs and all("/" in key for key in logs):
            self._buffered_metrics.update(logs)
            return
        if self._buffered_metrics:
            logs = {**logs, **self._buffered_metrics}
            self._buffered_metrics.clear()
        super().log(logs, start_time)

    def _preprocess_inputs(self, inputs):
        if not self.right_shift_logits:
            return inputs

        from dllm.utils.data import prepend_bos

        labels = inputs.get("labels")
        if labels is not None and torch.all(labels[:, 0] == -100):
            return inputs
        return prepend_bos(
            inputs,
            bos_token_id=self.processing_class.bos_token_id,
            label_pad_token_id=-100,
        )

    def _postprocess_outputs(self, outputs):
        if self.right_shift_logits:
            logits = outputs.logits
            outputs.logits = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
        return outputs

    def _compute_loss_weights(self, t, input_ids, masked_mask):
        b, l = input_ids.shape
        if self.loss_weight_type.startswith("cart"):
            match = re.search(r"geo_p:(0\.\d+)", self.loss_weight_type)
            geo_p = float(match.group(1)) if match else 0.3
            return cart_weight(masked_mask, t, p=geo_p)
        if self.loss_weight_type == "scheduler":
            return self.scheduler.weight(t).unsqueeze(1).expand(b, l)
        if self.loss_weight_type == "uniform":
            return torch.ones((b, l), device=input_ids.device, dtype=torch.float)
        raise NotImplementedError(f"Unknown loss_weight_type: {self.loss_weight_type}")

    def _get_terminator_tensor(self, device):
        """Chat turn-end tokens (im_end / eot_id), excluding EOS."""
        cache = self._terminator_tensor_cache
        if cache is not None:
            return cache.to(device) if cache.numel() else None

        from evals.metrics.dlm_utils import derive_stop_token_ids

        eos_id = self.processing_class.eos_token_id
        terms = sorted(
            t for t in derive_stop_token_ids(self.processing_class) if t != eos_id
        )
        self._terminator_tensor_cache = (
            torch.tensor(terms, dtype=torch.long)
            if terms
            else torch.tensor([], dtype=torch.long)
        )
        return self._terminator_tensor_cache.to(device) if terms else None

    def _extend_response_with_eos(self, input_ids, labels, attention_mask):
        """Extend each answer to ``eos_pad_to`` tokens; fill past the terminator with EOS."""
        eos_id = self.processing_class.eos_token_id
        pad_id = self.processing_class.pad_token_id
        term_tensor = self._get_terminator_tensor(input_ids.device)
        b, w = input_ids.shape

        starts = []
        needed = w
        for i in range(b):
            ans = (labels[i] != -100).nonzero(as_tuple=True)[0]
            start = int(ans[0]) if ans.numel() else None
            starts.append(start)
            if start is not None:
                needed = max(needed, start + self.eos_pad_to)

        if needed > w:
            grow = needed - w
            input_ids = torch.cat(
                [input_ids, input_ids.new_full((b, grow), pad_id)], dim=1
            )
            labels = torch.cat([labels, labels.new_full((b, grow), -100)], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat(
                    [attention_mask, attention_mask.new_zeros((b, grow))], dim=1
                )

        for i in range(b):
            if starts[i] is None:
                continue
            start = starts[i]
            end = start + self.eos_pad_to
            ans_positions = (labels[i] != -100).nonzero(as_tuple=True)[0]
            a_last = int(ans_positions[-1])

            fill_start = a_last + 1
            if term_tensor is not None:
                span = input_ids[i, start : a_last + 1]
                hit = torch.isin(span, term_tensor).nonzero(as_tuple=True)[0]
                if hit.numel() > 0:
                    fill_start = start + int(hit[0]) + 1

            if fill_start < end:
                input_ids[i, fill_start:end] = eos_id
                labels[i, fill_start:end] = eos_id
            if attention_mask is not None:
                attention_mask[i, start : min(end, attention_mask.shape[1])] = 1

        return input_ids, labels, attention_mask

    def _sample_timesteps(self, batch_size, device):
        return self.time_epsilon + (1 - self.time_epsilon) * torch.rand(
            batch_size, device=device
        )

    def _sample_and_denoise(self, model, input_ids, labels, attention_mask=None):
        assert self.processing_class.padding_side == "right"

        if self.eos_pad_to is not None:
            input_ids, labels, attention_mask = self._extend_response_with_eos(
                input_ids, labels, attention_mask
            )

        inputs = {"input_ids": input_ids, "labels": labels}
        if attention_mask is not None:
            inputs["attention_mask"] = attention_mask
        inputs = self._preprocess_inputs(inputs)

        input_ids, labels = inputs["input_ids"], inputs["labels"]
        attention_mask = inputs.get("attention_mask")
        b, l = input_ids.shape
        maskable_mask = labels != -100

        t = self._sample_timesteps(b, input_ids.device)
        p_mask = 1.0 - self.scheduler(t).unsqueeze(1).expand(b, l)
        masked_mask = (
            torch.rand((b, l), device=input_ids.device) < p_mask
        ) & maskable_mask
        noised_input_ids = torch.where(
            masked_mask, self.processing_class.mask_token_id, input_ids
        )

        outputs = self._postprocess_outputs(
            model(input_ids=noised_input_ids, attention_mask=attention_mask)
        )
        loss_weights = self._compute_loss_weights(t, input_ids, masked_mask)

        return {
            "outputs": outputs,
            "logits": outputs.logits,
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "t": t,
            "masked_mask": masked_mask,
            "maskable_mask": maskable_mask,
            "noised_input_ids": noised_input_ids,
            "loss_weights": loss_weights,
        }

    def _normalize_token_nll(self, token_nll, maskable_mask, b):
        if self.loss_norm_type == "token":
            token_nll = token_nll / maskable_mask.sum().clamp_min(1)
        elif self.loss_norm_type == "sequence":
            token_nll = token_nll / (
                maskable_mask.sum(-1, keepdim=True).clamp_min(1) * b
            )
        elif self.loss_norm_type == "batch":
            token_nll = token_nll / b
        else:
            raise ValueError(f"Invalid loss_norm_type: {self.loss_norm_type}")
        return token_nll.sum()

    def diffusion_nll(
        self, model, input_ids, labels, attention_mask=None, return_outputs=False
    ):
        art = self._sample_and_denoise(model, input_ids, labels, attention_mask)
        token_nll = F.cross_entropy(
            art["logits"].transpose(1, 2), art["input_ids"], reduction="none"
        )
        token_nll = (
            token_nll * art["loss_weights"] * art["masked_mask"].to(token_nll.dtype)
        )
        loss = self._normalize_token_nll(
            token_nll, art["maskable_mask"], art["input_ids"].shape[0]
        )
        return (loss, art["outputs"]) if return_outputs else loss

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        loss, outputs = self.diffusion_nll(
            model,
            inputs["input_ids"],
            inputs["labels"],
            inputs.get("attention_mask"),
            return_outputs=True,
        )
        return (loss, outputs) if return_outputs else loss

    @torch.no_grad()
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return (loss.detach(), None, None)

        logits = getattr(outputs, "logits", outputs)
        if isinstance(logits, torch.Tensor):
            logits = logits.detach().contiguous()
        labels = inputs.get("labels")
        if isinstance(labels, torch.Tensor):
            labels = labels.detach().contiguous()
        return (loss.detach(), logits, labels)
