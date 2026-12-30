import sys
from pathlib import Path

import yaml

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def runtime(config):
    runtime = config["runtime"]
    accel = runtime["accelerate"]
    trainer = runtime["trainer"]
    sft = config["tofu_sft"]
    unlearn = config["tofu_unlearn"]
    evaluation = config["tofu_eval"]
    for name, value in sft["trainer"].items():
        if type(value) is not int or value < 1:
            raise ValueError(f"tofu_sft.trainer.{name} must be a positive integer")

    return {
        "NCCL_NVLS_ENABLE": runtime["nccl"]["nvls_enable"],
        "NCCL_IB_DISABLE": runtime["nccl"]["ib_disable"],
        "DLM_OFFLOAD_ACCEL": accel["offload"],
        "DLM_STANDARD_ACCEL": accel["standard"],
        "DLM_EVAL_ACCEL": accel["evaluation"],
        "DLM_PORT": accel["port"],
        "DLM_TRAIN_BS": trainer["per_device_train_batch_size"],
        "DLM_GRAD_ACCUM": trainer["gradient_accumulation_steps"],
        "DLM_FIND_UNUSED": trainer["ddp_find_unused_parameters"],
        "SFT_SPLIT": sft["data"]["split"],
        "SFT_BATCH": sft["trainer"]["effective_batch_size"],
        "SFT_SAVE_EVERY": sft["trainer"]["save_every_epochs"],
        "SFT_EXPERIMENT": sft["experiment"],
        "SFT_STRATEGY": sft["checkpoints"]["strategy"],
        "SFT_LIMIT": sft["checkpoints"]["limit"],
        "SFT_STEPS": sft["checkpoints"]["steps"],
        "SFT_MODEL_ONLY": sft["checkpoints"]["model_only"],
        "TOFU_EXPERIMENT": unlearn["experiment"],
        "TOFU_STRATEGY": unlearn["checkpoints"]["strategy"],
        "TOFU_LIMIT": unlearn["checkpoints"]["limit"],
        "TOFU_METHODS": " ".join(unlearn["default_methods"]),
        "TOFU_OVERWRITE": evaluation["overwrite"],
        "TOFU_EVAL_DELAY": evaluation["parallel_delay_seconds"],
    }


def model(config, key):
    models = config["models"]
    if key == "llada2":
        key = "llada2.0"
    if key not in models:
        raise ValueError(f"Expected a model from: {', '.join(models)}")

    preset = models[key]
    profile = yaml.safe_load((CONFIGS / "model" / f"{preset['name']}.yaml").read_text())
    training = profile["dlm_training"]
    return {
        "MODEL": preset["name"],
        "MODEL_FAMILY": training["family"],
        "MODEL_CHECKPOINT": profile["model_args"]["pretrained_model_name_or_path"],
        "MODEL_TOKENIZER": profile["tokenizer_args"]["pretrained_model_name_or_path"],
        "RIGHT_SHIFT": str(training["right_shift_logits"]),
        "LOSS_WEIGHT": training["loss_weight_type"],
        "GRAD_CKPT": preset["gradient_checkpointing"],
        "FINETUNE_EPOCHS": config["tofu_sft"]["trainer"]["epochs"],
    }


def split(config, key, mode):
    if mode == "retain" and key == "retain100":
        key = config["tofu_eval"]["full_split"]
    for name, data in config["tofu_unlearn"]["splits"].items():
        result = {"FORGET": data["forget"], "HOLDOUT": data["holdout"]}
        if mode == "retain" and key == data["retain"]:
            return result
        if mode == "unlearn" and key in (name, data["forget"]):
            return dict(result, RETAIN=data["retain"], SPLIT_EPOCHS=data["epochs"])
    raise ValueError(f"Unknown {mode} split: {key}")


def method(config, key):
    unlearn = config["tofu_unlearn"]
    preset = unlearn["methods"].get(key, {})
    return {
        "EXP": preset.get("experiment", unlearn["experiment"]),
        "RETAIN_ALREADY_NULL": int(preset.get("forget_only", False)),
    }


def main(section, *args):
    config = yaml.safe_load((CONFIGS / "dlm/launcher.yaml").read_text())
    loaders = {"runtime": runtime, "model": model, "split": split, "method": method}
    for name, value in loaders[section](config, *args).items():
        if isinstance(value, bool):
            value = str(value).lower()
        if value is None or "\n" in str(value):
            raise ValueError(f"Expected a single value for {name}")
        print(f"{name}={value}")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (KeyError, ValueError, OSError, yaml.YAMLError) as error:
        sys.exit(f"DLM configuration error: {error}")
