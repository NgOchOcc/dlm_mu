from omegaconf import DictConfig, OmegaConf

from dlm_profiles import get_dlm_training_profile


def get_dlm_model(model_cfg: DictConfig):
    try:
        from dllm.utils import get_model as dllm_get_model
        from dllm.utils import get_tokenizer as dllm_get_tokenizer
        from dllm.utils.configs import ModelArguments as DLMModelArguments
    except ImportError as e:
        raise ImportError(
            "The `dllm` package is required. Install with: pip install -e dllm"
        ) from e

    # Register LLaDA/Dream with transformers Auto* before loading.
    for pipeline in ("llada", "dream"):
        try:
            __import__(f"dllm.pipelines.{pipeline}.models")
        except ImportError:
            pass

    profile = get_dlm_training_profile(model_cfg.dlm_training.family)
    model_args = OmegaConf.to_container(model_cfg.model_args, resolve=True)
    tokenizer_args = OmegaConf.to_container(model_cfg.tokenizer_args, resolve=True)
    dllm_args = DLMModelArguments(
        model_name_or_path=model_args["pretrained_model_name_or_path"],
        dtype=model_args.get("torch_dtype", "bfloat16"),
        load_in_4bit=model_args.get("load_in_4bit", False),
        attn_implementation=model_args.get("attn_implementation", None),
        lora=model_args.get("lora", False),
    )
    model = dllm_get_model(model_args=dllm_args)
    tokenizer_dllm_args = DLMModelArguments(
        model_name_or_path=tokenizer_args["pretrained_model_name_or_path"],
        dtype=model_args.get("torch_dtype", "bfloat16"),
    )
    tokenizer = dllm_get_tokenizer(model_args=tokenizer_dllm_args)

    model_type = str(getattr(model.config, "model_type", "")).lower()
    expected_type = "dream" if profile.family == "dream" else "llada"
    if model_type != expected_type.lower():
        raise ValueError(
            f"model profile {profile.family!r} expects model_type "
            f"{expected_type!r}, loaded {model_type!r}"
        )
    return model, tokenizer
