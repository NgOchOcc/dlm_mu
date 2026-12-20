import os
from typing import Any, Dict

import torch
from omegaconf import DictConfig, open_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

hf_home = os.getenv("HF_HOME", default=None)

MODEL_REGISTRY: Dict[str, Any] = {}


def _register_model(model_class):
    MODEL_REGISTRY[model_class.__name__] = model_class


def get_dtype(model_args):
    with open_dict(model_args):
        torch_dtype = model_args.pop("torch_dtype", None)
    if model_args.get("attn_implementation") == "flash_attention_2":
        assert torch_dtype in ["float16", "bfloat16"]
    if torch_dtype == "float16":
        return torch.float16
    if torch_dtype == "bfloat16":
        return torch.bfloat16
    return torch.float32


def get_model(model_cfg: DictConfig):
    if model_cfg.get("model_type") == "dlm":
        from model.dlm import get_dlm_model

        return get_dlm_model(model_cfg)

    model_args = model_cfg.model_args
    tokenizer_args = model_cfg.tokenizer_args
    torch_dtype = get_dtype(model_args)
    model_handler = model_cfg.get("model_handler", "AutoModelForCausalLM")

    if model_handler == "ProbedLlamaForCausalLM":
        from model.probe import ProbedLlamaForCausalLM

        _register_model(ProbedLlamaForCausalLM)

    model_cls = MODEL_REGISTRY[model_handler]
    with open_dict(model_args):
        model_path = model_args.pop("pretrained_model_name_or_path")

    model = model_cls.from_pretrained(
        pretrained_model_name_or_path=model_path,
        torch_dtype=torch_dtype,
        **model_args,
        cache_dir=hf_home,
    )
    tokenizer = get_tokenizer(tokenizer_args)
    return model, tokenizer


def _add_or_replace_eos_token(tokenizer, eos_token: str) -> None:
    tokenizer.add_special_tokens({"eos_token": eos_token})


def get_tokenizer(tokenizer_cfg: DictConfig):
    tokenizer = AutoTokenizer.from_pretrained(**tokenizer_cfg, cache_dir=hf_home)

    if tokenizer.eos_token_id is None:
        _add_or_replace_eos_token(tokenizer, eos_token="<|endoftext|>")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


_register_model(AutoModelForCausalLM)
