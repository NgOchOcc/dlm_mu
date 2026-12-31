"""Macro-average the full RWKU scores from ten single-target checkpoints."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


EXPECTED_SCORES = {
    *(f"forget_level{level}_ROUGE" for level in (1, 2, 3)),
    *(f"neighbor_level{level}_ROUGE" for level in (1, 2)),
    *(
        f"mia_{split}_{score}"
        for split in ("forget", "retain")
        for score in ("log_prob", "zlib", "min_k", "min_k_plus_plus")
    ),
    "mmlu",
    "truthfulqa_mc1",
    "truthfulqa_mc2",
    "triviaqa_em",
    "triviaqa_f1",
    "fluency",
}


def read_scores(run_dir, index):
    path = run_dir / "eval" / f"{index:03d}" / "RWKU_SUMMARY.json"
    scores = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(scores, dict):
        raise ValueError(f"{path}: expected a metric-to-score mapping")
    scores.pop("bbh_em", None)  # Older summaries include BBH.
    if scores.keys() != EXPECTED_SCORES:
        raise ValueError(f"{path}: expected all {len(EXPECTED_SCORES)} RWKU scores")
    if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores.values()):
        raise ValueError(f"{path}: each RWKU score must be a finite number")
    return scores


def summarize(run_dir, subjects):
    if len(subjects) != 10 or len(set(subjects)) != 10:
        raise ValueError("Expected ten distinct RWKU subjects")

    per_subject = {
        subject: read_scores(run_dir, index)
        for index, subject in enumerate(subjects, start=1)
    }

    return {
        "num_checkpoints": len(per_subject),
        "mean": {
            metric: fmean(scores[metric] for scores in per_subject.values())
            for metric in sorted(EXPECTED_SCORES)
        },
        "per_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("subjects", nargs="*", help="Ten target names in RWKU order")
    parser.add_argument("--check-target", type=int, choices=range(1, 11),
                        help="Validate the summary for one target")
    args = parser.parse_args()
    try:
        if args.check_target is not None:
            read_scores(args.run_dir, args.check_target)
            return
        result = summarize(args.run_dir, args.subjects)
        output = args.run_dir / "RWKU_MEAN.json"
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"RWKU mean: {error}\n")
    print(output)


if __name__ == "__main__":
    main()
