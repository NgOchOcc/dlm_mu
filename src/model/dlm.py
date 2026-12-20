from omegaconf import DictConfig, OmegaConf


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

    model_args = OmegaConf.to_container(model_cfg.model_args, resolve=True)
    dllm_args = DLMModelArguments(
        model_name_or_path=model_args["pretrained_model_name_or_path"],
        dtype=model_args.get("torch_dtype", "bfloat16"),
        load_in_4bit=model_args.get("load_in_4bit", False),
        attn_implementation=model_args.get("attn_implementation", None),
        lora=model_args.get("lora", False),
    )
    model = dllm_get_model(model_args=dllm_args)
    tokenizer = dllm_get_tokenizer(model_args=dllm_args)
    return model, tokenizer
