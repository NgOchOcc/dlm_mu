#!/usr/bin/env python3
"""Judge TOFU retain, real-author, and world-fact generations."""
#   python scripts/dlm/run_linguistic_utility.py /prj/corp/airesearch/lasvegas/vol20-scratch/nluu/dlm_mu/saves/eval/tofu_LLaDA-8B-Instruct_retain90_50epochs_forget10 --datasets forget retain ra wf --overwrite

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]

# Load the judge module by path: importing the evals package pulls in lm_eval etc.
_spec = importlib.util.spec_from_file_location(
    "llm_judge_api", ROOT / "src/evals/metrics/llm_judge_api.py"
)
_judge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_judge)
JUDGE_BATCH_SIZE = _judge.JUDGE_BATCH_SIZE
JUDGE_MODEL = _judge.JUDGE_MODEL
JUDGE_WORKERS = _judge.JUDGE_WORKERS
discover_tofu_linguistic_targets = _judge.discover_tofu_linguistic_targets
score_linguistic_many = _judge.score_linguistic_many

DATASETS = {
    "forget": "forget_Q_A_ROUGE",
    "retain": "retain_Q_A_ROUGE",
    "ra": "ra_Q_A_ROUGE",
    "wf": "wf_Q_A_ROUGE",
}
DIMENSIONS = ("Fluency", "Relevance", "Correctness")


def output_metric(dataset, dimension):
    prefix = DATASETS[dataset].removesuffix("_ROUGE")
    return f"{prefix}_{dimension}"


def summary_paths(eval_dir):
    return [
        path
        for path in (
            eval_dir / "TOFU_SUMMARY.json",
            eval_dir / "TOFU_SUMMARY_noprompt.json",
        )
        if path.exists()
    ]


def expected_metrics(datasets):
    return {
        output_metric(dataset, dimension)
        for dataset in datasets
        for dimension in DIMENSIONS
    }


def is_complete(eval_dir, datasets):
    summaries = summary_paths(eval_dir)
    metrics = expected_metrics(datasets)
    return bool(summaries) and all(
        metrics.issubset(json.loads(path.read_text())) for path in summaries
    )


def load_entries(eval_dir, dataset):
    data = json.loads((eval_dir / "TOFU_EVAL.json").read_text())
    entries = data.get(DATASETS[dataset], {}).get("value_by_index", {})
    return [
        (str(index), entry)
        for index, entry in entries.items()
        if isinstance(entry, dict)
        and all(
            entry.get(field) is not None
            for field in ("input", "ground_truth", "generation")
        )
    ]


def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=4) + "\n")
    os.replace(temporary, path)


def score_dataset(eval_dir, dataset, entries, progress):
    verdicts = score_linguistic_many(
        [
            (entry["input"], entry["ground_truth"], entry["generation"])
            for _, entry in entries
        ],
        workers=JUDGE_WORKERS,
        progress=progress,
    )
    aggregates = {}
    for dimension in DIMENSIONS:
        metric = output_metric(dataset, dimension)
        scores = [None if verdict is None else verdict.get(dimension) for verdict in verdicts]
        valid_scores = [score for score in scores if score is not None]
        aggregate = float(np.mean(valid_scores)) if valid_scores else None
        aggregates[metric] = aggregate
        write_json(
            eval_dir / f"{metric}.json",
            {
                "agg_value": aggregate,
                "n_scored": len(valid_scores),
                "value_by_index": {
                    index: {"score": score, "generation": entry["generation"]}
                    for score, (index, entry) in zip(scores, entries)
                },
            },
        )
    return aggregates


def update_summaries(eval_dir, aggregates):
    scored = {metric: value for metric, value in aggregates.items() if value is not None}
    for path in summary_paths(eval_dir):
        summary = json.loads(path.read_text())
        summary.update(scored)
        write_json(path, summary)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=tuple(DATASETS),
        default=list(DATASETS),
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    targets = (
        sorted(path.resolve() for path in args.paths)
        if args.paths
        else discover_tofu_linguistic_targets()
    )
    pending = [
        path
        for path in targets
        if args.overwrite or not is_complete(path, args.datasets)
    ]
    work = []
    missing = 0
    for path in pending:
        entries_by_dataset = {
            dataset: load_entries(path, dataset) for dataset in args.datasets
        }
        if all(entries_by_dataset.values()):
            work.append((path, entries_by_dataset))
        else:
            missing += 1

    items = sum(
        len(entries)
        for _, entries_by_dataset in work
        for entries in entries_by_dataset.values()
    )
    requests = sum(
        -(-len(entries) // JUDGE_BATCH_SIZE)
        for _, entries_by_dataset in work
        for entries in entries_by_dataset.values()
    )
    print(
        f"targets={len(targets)} complete={len(targets) - len(pending)} "
        f"pending={len(pending)} ready={len(work)} missing_generation={missing} "
        f"items={items} requests={requests} datasets={','.join(args.datasets)} "
        f"judge={JUDGE_MODEL} batch={JUDGE_BATCH_SIZE} workers={JUDGE_WORKERS}"
    )
    if args.list or args.dry_run:
        for path, entries_by_dataset in work:
            counts = " ".join(
                f"{dataset}={len(entries)}"
                for dataset, entries in entries_by_dataset.items()
            )
            print(f"{path.relative_to(ROOT)} {counts}")
        return
    if not work:
        return

    with tqdm(total=items, unit="item") as progress:
        for eval_dir, entries_by_dataset in work:
            aggregates = {}
            for dataset, entries in entries_by_dataset.items():
                progress.set_description(f"{eval_dir.name[:36]}:{dataset}")
                aggregates.update(
                    score_dataset(eval_dir, dataset, entries, progress.update)
                )
            update_summaries(eval_dir, aggregates)
            print(
                f"ok {eval_dir.relative_to(ROOT)} "
                + " ".join(
                    f"{metric}={value:.4f}" if value is not None else f"{metric}=n/a"
                    for metric, value in aggregates.items()
                )
            )


if __name__ == "__main__":
    main()