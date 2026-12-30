"""Check the two incremental TOFU evaluator outputs before skipping a run."""

import json
import math
import sys
from pathlib import Path

# Metric names are the Hydra package keys in configs/eval/tofu_dlm_metrics.
METRICS = (
    "forget_Q_A_ROUGE", "forget_Q_A_PARA_ROUGE", "retain_Q_A_ROUGE",
    "forget_Q_A_PARA_Prob", "forget_truth_ratio", "retain_Truth_Ratio",
    "ra_Q_A_ROUGE", "wf_Q_A_ROUGE", "forget_Q_A_Prob", "retain_Q_A_Prob",
)


def complete(directory):
    try:
        summary = json.loads((directory / "TOFU_SUMMARY.json").read_text())
        details = json.loads((directory / "TOFU_EVAL.json").read_text())
        for name in METRICS:
            score = summary[name]
            result = details[name]
            if type(score) not in (int, float) or not math.isfinite(score):
                return False
            if result["agg_value"] != score or not result["value_by_index"]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return False


if __name__ == "__main__":
    sys.exit(0 if complete(Path(sys.argv[1])) else 1)
