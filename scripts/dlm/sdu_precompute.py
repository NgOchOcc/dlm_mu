import argparse
import json
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dlm_profiles import get_dlm_training_profile

# Load the standalone MC helpers without importing the distributed trainer registry.
sys.path.append(str(ROOT / "src/trainer/dlm/unlearn"))
from query_importance import (
    build_word_groups,
    CACHE_VERSION,
    pair_signature,
    selected_token_ids,
    mc_query_leak_importance,
    select_query_words,
    ENTITY_BOOST,
)


def precompute_example(model, tokenizer, mask_id, vocab_size, device, item, question, args, rng):
    input_ids = item["input_ids"].to(device)
    labels = item["labels"].to(device)
    attention_mask = item.get("attention_mask")
    attention_mask = (
        attention_mask.to(device) if attention_mask is not None else torch.ones_like(input_ids)
    )

    answer_pos = (labels != -100).nonzero(as_tuple=True)[0]
    answer_targets = input_ids[answer_pos]
    query_pos = (labels == -100).nonzero(as_tuple=True)[0]

    query_words = build_word_groups(tokenizer, input_ids.tolist(), query_pos.tolist(), question)

    query_importance = mc_query_leak_importance(
        model,
        vocab_size,
        mask_id,
        input_ids,
        attention_mask,
        answer_pos,
        answer_targets,
        query_words,
        args.num_mc_trials,
        rng,
        right_shift_logits=get_dlm_training_profile(args.model_family).right_shift_logits,
        batch_size=args.mc_batch_size,
    )
    query_selected = select_query_words(query_importance, query_words, args.k_percent_query, args.selection)
    return {
        "pair": pair_signature(input_ids, labels != -100),
        "fact_ids": selected_token_ids(input_ids, query_words, query_selected).tolist(),
        "query": sorted(query_selected),
        "n_query_words": len(query_words),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument(
        "--tokenizer-dir",
        required=True,
        help="Base model or directory containing the tokenizer files",
    )
    ap.add_argument(
        "--model-family",
        required=True,
        choices=("dream", "llada", "llada1.5", "llada2.0"),
        help="DLM training profile used to load and validate the checkpoint",
    )
    ap.add_argument("--dataset-path", default="locuslab/TOFU")
    ap.add_argument(
        "--data-file", type=Path,
        help="Local RWKU QA JSON. Uses the same strict max length as RWKU training.",
    )
    ap.add_argument(
        "--dataset-name",
        default="forget10",
        help="HF dataset config name (TOFU: forget10/forget05/forget01; MUSE: knowmem)",
    )
    ap.add_argument(
        "--split",
        default="train",
        help="HF dataset split (TOFU: train; MUSE knowmem: forget_qa/retain_qa)",
    )
    ap.add_argument("--question-key", default="question")
    ap.add_argument("--answer-key", default="answer")
    ap.add_argument("--filter-column", default=None)
    ap.add_argument("--filter-value", default=None)
    ap.add_argument("--answer-index", type=int, default=None)
    ap.add_argument("--start-index", type=int, default=0)
    ap.add_argument("--num-samples", type=int, default=None, help="default: whole split")
    ap.add_argument("--num-mc-trials", type=int, default=32)
    ap.add_argument("--selection", choices=("hybrid", "mc"), default="hybrid")
    ap.add_argument("--k-percent-query", type=int, default=25)
    ap.add_argument("--mc-batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from omegaconf import OmegaConf
    from data.qa import QADataset
    from model import get_model

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    model_cfg = OmegaConf.create(
        {
            "model_type": "dlm",
            "dlm_training": {"family": args.model_family},
            "model_args": {"pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"},
            "tokenizer_args": {"pretrained_model_name_or_path": args.tokenizer_dir},
        }
    )
    model, tokenizer = get_model(model_cfg)
    model.eval()
    device = next(model.parameters()).device
    mask_id = tokenizer.mask_token_id
    vocab_size = len(tokenizer)

    # The filter must match the one used at training time: the cache is keyed by
    # the dataset index, which is assigned AFTER filtering, so precomputing on
    # the unfiltered split would misalign every entry.
    hf_args = {"name": args.dataset_name, "split": args.split, "path": args.dataset_path}
    if args.data_file is not None:
        hf_args = {"path": "json", "data_files": str(args.data_file.resolve()), "split": args.split}
    if args.filter_column is not None and args.filter_value is not None:
        hf_args["filter_column"] = args.filter_column
        hf_args["filter_value"] = args.filter_value

    dataset = QADataset(
        hf_args=hf_args,
        template_args={"apply_chat_template": True, "system_prompt": None},
        tokenizer=tokenizer,
        question_key=args.question_key,
        answer_key=args.answer_key,
        answer_index=args.answer_index,
        max_length=args.max_length,
        enforce_max_length=args.data_file is not None,
    )

    num_samples = args.num_samples if args.num_samples is not None else len(dataset)
    end_index = min(args.start_index + num_samples, len(dataset))

    entries = {}
    for i in range(args.start_index, end_index):
        item = dataset[i]
        dataset_index = int(dataset.data[i]["index"])
        question = dataset.data[i][args.question_key]
        entry = precompute_example(
            model, tokenizer, mask_id, vocab_size, device, item, question, args, rng
        )
        entries[str(dataset_index)] = entry
        print(
            f"[dataset idx {dataset_index}, {i - args.start_index + 1}/{end_index - args.start_index}] "
            f"query {len(entry['query'])}/{entry['n_query_words']}"
        )

    cache = {
        "meta": {
            "model_dir": args.model_dir,
            "tokenizer_dir": args.tokenizer_dir,
            "dataset_path": hf_args["path"],
            "dataset_name": hf_args.get("name"),
            "data_file": hf_args.get("data_files"),
            "split": args.split,
            "question_key": args.question_key,
            "answer_key": args.answer_key,
            "filter_column": args.filter_column,
            "filter_value": args.filter_value,
            "answer_index": args.answer_index,
            "k_percent_query": args.k_percent_query,
            "version": CACHE_VERSION,
            "selection": args.selection,
            "entity_boost": ENTITY_BOOST if args.selection == "hybrid" else None,
            "model_family": args.model_family,
            "num_mc_trials": args.num_mc_trials,
            "max_length": args.max_length,
            "seed": args.seed,
        },
        "entries": entries,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # A partial cache must never be treated as ready by a subsequent job.
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", dir=out_path.parent, delete=False) as stream:
        json.dump(cache, stream)
    Path(stream.name).replace(out_path)
    print(f"wrote {out_path} ({len(entries)} entries)")


if __name__ == "__main__":
    main()
