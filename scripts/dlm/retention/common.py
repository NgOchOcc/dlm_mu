"""Shared helpers for the retention diagnostics (docs/retention.md, Part II)."""

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
TEACHER = os.path.join(ROOT, "saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")


def load_model(path, dtype):
    from omegaconf import OmegaConf
    from model.dlm import get_dlm_model

    cfg = OmegaConf.create({"model_args": {"pretrained_model_name_or_path": path, "torch_dtype": dtype}})
    model, tokenizer = get_dlm_model(cfg)
    model.eval().requires_grad_(False)
    return model, tokenizer


def fp32_exact():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def batches(states, batch_size):
    """Group states by length (stable order) into padded batches; yields (indices, ids, attn, masks)."""
    order = sorted(range(len(states)), key=lambda i: len(states[i]["ids"]))
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        width = max(len(states[i]["ids"]) for i in idx)
        ids = torch.zeros(len(idx), width, dtype=torch.long)
        attn = torch.zeros(len(idx), width, dtype=torch.long)
        mask = torch.zeros(len(idx), width, dtype=torch.bool)
        for row, i in enumerate(idx):
            n = len(states[i]["ids"])
            ids[row, :n] = states[i]["noised"]
            attn[row, :n] = states[i]["attn"]
            mask[row, :n] = states[i]["mask"]
        yield idx, ids, attn, mask


@torch.no_grad()
def masked_logits(model, ids, attn, mask, vocab_size):
    """Logits at the masked positions of each row, as a list of [n_masked_i, V] fp32 tensors."""
    logits = model(input_ids=ids.cuda(), attention_mask=attn.cuda()).logits[..., :vocab_size].float()
    return [logits[row][mask[row].cuda()] for row in range(ids.shape[0])]
