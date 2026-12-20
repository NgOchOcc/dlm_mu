"""Plot correctness, fluency, and relevance scores from a probe JSON file."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METRICS = (
    ("Correctness", "#d62728"),
    ("Fluency", "#1f77b4"),
    ("Relevance", "#2ca02c"),
)

SPLIT_LABELS = {
    "forget": "Forget-set",
    "retain": "Retain-set",
    "ra": "Real Authors",
    "wf": "World Facts",
}

DISPLAY_NAMES = {
    "base": "Base",
    "retain-only": "Retain-only",
    "diru": "DiRU",
    "npo": "NPO",
    "wga": "WGA",
    "simnpo": "SimNPO",
}


def load_scores(path, split):
    """Load and validate the judge scores used by the chart."""
    with Path(path).open() as handle:
        records = json.load(handle)

    if not isinstance(records, list) or not records:
        raise ValueError("Expected a non-empty JSON list of method records.")

    scores = []
    fields = {label: f"{split}_Q_A_{label}" for label, _ in METRICS}
    required = list(fields.values())
    for record in records:
        if not isinstance(record, dict) or "type" not in record:
            raise ValueError("Every record must be an object with a 'type' field.")
        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"{record['type']!r} is missing fields: {missing}")
        scores.append(
            {
                "method": DISPLAY_NAMES.get(record["type"], record["type"]),
                **{label: float(record[field]) for label, field in fields.items()},
            }
        )
    return scores


def plot(scores, output, split, dpi=200):
    """Write one grouped bar chart for the requested split's judge scores."""
    methods = [row["method"] for row in scores]
    x = np.arange(len(methods))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    offsets = np.arange(len(METRICS)) - (len(METRICS) - 1) / 2

    for offset, (label, color) in zip(offsets, METRICS):
        values = [row[label] for row in scores]
        bars = ax.bar(x + offset * width, values, width, label=label, color=color,
                      edgecolor="white", linewidth=0.8)
        ax.bar_label(bars, labels=[f"{value:.2f}" for value in values],
                     padding=3, fontsize=8, rotation=90)

    ax.set_title(f"{SPLIT_LABELS[split]} LLM-judge scores by method",
                 fontsize=14, pad=12)
    ax.set_xlabel("Method", fontsize=12)
    ax.set_ylabel("Score (0–10)", fontsize=12)
    ax.set_xticks(x, methods)
    ax.set_ylim(0, 10.8)
    ax.set_yticks(range(0, 11, 2))
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3,
              frameon=False)
    note = (
        "Raw judge scores; lower Correctness on the forget set indicates better forgetting."
        if split == "forget"
        else "Raw judge scores; higher is better for all three metrics."
    )
    fig.text(0.5, 0.015, note, ha="center", fontsize=9, style="italic")
    fig.tight_layout(rect=(0, 0.08, 1, 1))

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "input",
        nargs="?",
        default="/Users/luungoc/Downloads/probe.json",
        help="Probe JSON file.",
    )
    parser.add_argument("--output", default="plots/probe_judge_barchart.png")
    parser.add_argument("--split", choices=SPLIT_LABELS, default="forget")
    parser.add_argument("--dpi", type=int, default=200)
    args = parser.parse_args()

    scores = load_scores(args.input, args.split)
    print(f"wrote {plot(scores, args.output, args.split, args.dpi)}")


if __name__ == "__main__":
    main()
