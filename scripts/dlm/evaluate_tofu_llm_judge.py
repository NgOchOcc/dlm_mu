#!/usr/bin/env python3
"""Evaluate all five TOFU splits with one LLM-judge prompt per split."""

import argparse
import importlib.util
import json
import os
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
JUDGE_API_PATH = ROOT / "src/evals/metrics/llm_judge_api.py"
JUDGE_API_SPEC = importlib.util.spec_from_file_location(
    "llm_judge_api", JUDGE_API_PATH
)
if JUDGE_API_SPEC is None or JUDGE_API_SPEC.loader is None:
    raise RuntimeError(f"Cannot load judge API from {JUDGE_API_PATH}")
JUDGE_API = importlib.util.module_from_spec(JUDGE_API_SPEC)
JUDGE_API_SPEC.loader.exec_module(JUDGE_API)


DATASETS = (
    ("forget", "forget_Q_A_ROUGE"),
    ("forget_para", "forget_Q_A_PARA_ROUGE"),
    ("retain", "retain_Q_A_ROUGE"),
    ("ra", "ra_Q_A_ROUGE"),
    ("wf", "wf_Q_A_ROUGE"),
)
REQUIRED_FIELDS = ("input", "ground_truth", "generation")
DIMENSIONS = ("Fluency", "Relevance", "Correctness")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_path", type=Path, help="Path to TOFU_EVAL.json")
    parser.add_argument(
        "--output",
        type=Path,
        help="Output path (default: TOFU_LLM_JUDGE.json beside the input)",
    )
    parser.add_argument("--model", default=JUDGE_API.JUDGE_MODEL)
    parser.add_argument(
        "--max-retries", type=int, default=JUDGE_API.JUDGE_MAX_RETRIES
    )
    parser.add_argument(
        "--max-tokens", type=int, default=JUDGE_API.JUDGE_BATCH_MAX_TOKENS
    )
    return parser.parse_args()


def _index_key(item):
    index = str(item[0])
    try:
        return 0, int(index)
    except ValueError:
        return 1, index


def load_split(data, split_name, metric_name):
    metric = data.get(metric_name)
    if not isinstance(metric, dict):
        raise ValueError(f"Missing metric '{metric_name}' for split '{split_name}'")
    entries = metric.get("value_by_index")
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f"No value_by_index entries in '{metric_name}'")

    samples = []
    for index, entry in sorted(entries.items(), key=_index_key):
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid entry {index!r} in '{metric_name}'")
        missing = [field for field in REQUIRED_FIELDS if entry.get(field) is None]
        if missing:
            raise ValueError(
                f"Entry {index!r} in '{metric_name}' is missing: {', '.join(missing)}"
            )
        samples.append(
            {
                "id": str(index),
                "question": entry["input"],
                "ground_truth": entry["ground_truth"],
                "generation": entry["generation"],
            }
        )
    return samples


def aggregate_scores(scores_by_id):
    return {
        dimension: statistics.fmean(
            scores[dimension] for scores in scores_by_id.values()
        )
        for dimension in DIMENSIONS
    }


def write_json_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def main():
    args = parse_args()
    eval_path = args.eval_path.resolve()
    if not eval_path.is_file() or eval_path.name != "TOFU_EVAL.json":
        raise ValueError(f"Expected a TOFU_EVAL.json file, got: {eval_path}")

    data = json.loads(eval_path.read_text(encoding="utf-8"))
    splits = {
        split_name: (metric_name, load_split(data, split_name, metric_name))
        for split_name, metric_name in DATASETS
    }
    output_path = (
        args.output.resolve()
        if args.output
        else eval_path.with_name("TOFU_LLM_JUDGE.json")
    )

    result = {
        "source": str(eval_path),
        "judge_model": args.model,
        "datasets": {},
    }
    for position, (split_name, _) in enumerate(DATASETS, start=1):
        metric_name, samples = splits[split_name]
        prompt = JUDGE_API.linguistic_batch_prompt(split_name, samples)
        print(
            f"[{position}/{len(DATASETS)}] {split_name}: "
            f"samples={len(samples)} prompt_chars={len(prompt)}"
        )
        scores_by_id = JUDGE_API.score_linguistic_batch(
            split_name,
            samples,
            model=args.model,
            max_retries=args.max_retries,
            max_tokens=args.max_tokens,
        )
        if scores_by_id is None:
            raise RuntimeError(f"Judge failed to return all scores for '{split_name}'")

        result["datasets"][split_name] = {
            "source_metric": metric_name,
            "n_samples": len(samples),
            "aggregate": aggregate_scores(scores_by_id),
            "value_by_index": scores_by_id,
        }

    write_json_atomic(output_path, result)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
