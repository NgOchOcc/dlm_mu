"""Macro-average the full RWKU scores from ten single-target checkpoints."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean


def summarize(run_dir, subjects):
    if len(subjects) != 10 or len(set(subjects)) != 10:
        raise ValueError("Expected ten distinct RWKU subjects")

    per_subject = {}
    metrics = None
    for index, subject in enumerate(subjects, start=1):
        path = run_dir / "eval" / f"{index:03d}" / "RWKU_SUMMARY.json"
        scores = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(scores, dict) or len(scores) != 20:
            raise ValueError(f"{path}: expected all 20 RWKU scores")
        if any(type(score) not in (int, float) or not math.isfinite(score) for score in scores.values()):
            raise ValueError(f"{path}: each RWKU score must be a finite number")
        if metrics is not None and scores.keys() != metrics:
            raise ValueError(f"{path}: metrics differ from the other checkpoints")
        metrics = scores.keys()
        per_subject[subject] = scores

    return {
        "num_checkpoints": len(per_subject),
        "mean": {
            metric: fmean(scores[metric] for scores in per_subject.values())
            for metric in sorted(metrics)
        },
        "per_subject": per_subject,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("subjects", nargs=10, help="Target names in RWKU order")
    args = parser.parse_args()
    try:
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
