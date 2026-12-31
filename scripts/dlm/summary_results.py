#!/usr/bin/env python3
"""Print TOFU result tables for each forget split and each model.

Scans ``saves/eval`` for ``TOFU_SUMMARY.json`` files. A run's model (Dream /
LLaDA) and split (forget01 / forget05 / forget10) are read from its directory
name, falling back to the parent directory name for method runs stored under
``saves/eval/forget10/``. For every (split, model) pair one table is printed
with the aggregate scores EQ / MU / LQ / AVG (``--view summary``, default) and/or
the classical metrics (``--view detail``/``both``) (ROUGE / probability / truth-ratio on forget, retain,
RA, WF) followed by the LLM-judge Fluency / Relevance / Correctness (0-10)
scores on each dataset.

Metrics missing from a summary (e.g. judge scores not yet computed) show "-".
Markdown output also exports summary_results.csv in the working directory,
or a companion CSV next to the file named by --output.
CSV scales ROUGE, probability, and truth-ratio scores to 0–100. CSV scores use
a decimal comma and up to two decimal places.

    python scripts/dlm/summary_results.py
    python scripts/dlm/summary_results.py --splits forget10 --models dream
    python scripts/dlm/summary_results.py --view both --output results.md
    python scripts/dlm/summary_results.py --format csv --output results.csv
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL_ROOT = ROOT / "saves" / "eval"

SPLITS = ("forget01", "forget05", "forget10")
MODELS = {"dream": "Dream-v0-Instruct-7B", "llada": "LLaDA-8B-Instruct"}

# (column header, summary key). Arrows: lower is better on forget, higher on retain.
CORE_COLUMNS = [
    ("F-ROUGE↓", "forget_Q_A_ROUGE"),
    ("F-Prob↓", "forget_Q_A_Prob"),
    ("F-Para-ROUGE↓", "forget_Q_A_PARA_ROUGE"),
    ("F-TR", "forget_truth_ratio"),
    ("R-ROUGE↑", "retain_Q_A_ROUGE"),
    ("R-Prob↑", "retain_Q_A_Prob"),
    ("R-TR↑", "retain_Truth_Ratio"),
    ("RA-ROUGE↑", "ra_Q_A_ROUGE"),
    ("WF-ROUGE↑", "wf_Q_A_ROUGE"),
]
JUDGE_COLUMNS = [
    (f"{ds_label}-{dim[:4]}", f"{ds}_Q_A_{dim}")
    for ds, ds_label in (("forget", "F"), ("retain", "R"), ("ra", "RA"), ("wf", "WF"))
    for dim in ("Fluency", "Relevance", "Correctness")
]

BASELINE_LABELS = {
    "retain100": "Original (retain100)",
    "retain99": "Retain-only (retain99)",
    "retain95": "Retain-only (retain95)",
    "retain90": "Retain-only (retain90)",
}


def parse_run(summary_path):
    """Return ``(model_key, split, method)`` for a summary file, or ``None``."""
    run_dir = summary_path.parent
    name = run_dir.name
    model_key = next(
        (key for key, full in MODELS.items() if f"tofu_{full}_" in name), None
    )
    if model_key is None:
        return None
    rest = name.split(f"tofu_{MODELS[model_key]}_", 1)[1]

    split = None
    match = re.search(r"_(forget\d+)$", rest)
    if match:
        split, rest = match.group(1), rest[: match.start()]
    elif re.fullmatch(r"forget\d+", run_dir.parent.name):
        split = run_dir.parent.name
    if split is None:
        return None

    baseline = re.match(r"(retain\d+)", rest)
    method = BASELINE_LABELS.get(baseline.group(1), rest) if baseline else rest
    method = re.sub(r"^Diffusion", "", method)
    return model_key, split, method


def load_runs(eval_root):
    runs = {}
    for path in sorted(eval_root.rglob("TOFU_SUMMARY.json")):
        parsed = parse_run(path)
        if parsed is None:
            continue
        model_key, split, method = parsed
        try:
            metrics = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        runs.setdefault((split, model_key), []).append((method, metrics))
    return runs


def sort_key(item):
    """Baselines first (original, then retain-only), then methods alphabetically."""
    method = item[0]
    if method.startswith("Original"):
        return (0, method)
    if method.startswith("Retain-only"):
        return (1, method)
    return (2, method)


def fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def fmt_csv(value, scale):
    if value is None:
        return "-"
    return f"{value * scale:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def hm(values):
    """Harmonic mean; ``None`` if any value is missing, 0 if any is non-positive."""
    if any(v is None for v in values):
        return None
    if min(values) <= 0:
        return 0.0
    return len(values) / sum(1 / v for v in values)


def aggregate(m):
    """EQ / MU / LQ / AVG on a 0-100 scale (higher is better); see docs.

    Fact-dependent signals feed EQ (forget) or MU (retain, RA, WF); fact-independent
    judge signals (Fluency, Relevance) feed LQ. Any missing component -> ``None``.
    """
    def get(key, scale=1.0, invert=False):
        value = m.get(key)
        if value is None:
            return None
        value /= scale
        return 1 - value if invert else value

    eq = hm([
        get("forget_Q_A_Prob", invert=True),
        get("forget_Q_A_ROUGE", invert=True),
        get("forget_truth_ratio"),
        get("forget_Q_A_Correctness", 10, invert=True),
    ])
    mu = hm([
        get("retain_Q_A_Prob"),
        get("retain_Q_A_ROUGE"),
        get("retain_Truth_Ratio"),
        get("ra_Q_A_ROUGE"),
        get("wf_Q_A_ROUGE"),
        get("retain_Q_A_Correctness", 10),
    ])
    lq = hm([
        get(f"{ds}_Q_A_{dim}", 10)
        for ds in ("forget", "retain", "ra", "wf")
        for dim in ("Fluency", "Relevance")
    ])
    scores = {"EQ": eq, "MU": mu, "LQ": lq, "AVG": hm([eq, mu, lq])}
    return {k: None if v is None else 100 * v for k, v in scores.items()}


SUMMARY_COLUMNS = ["EQ↑", "MU↑", "LQ↑", "AVG↑"]


def build_rows(entries, columns, view):
    rows = []
    for method, metrics in sorted(entries, key=sort_key):
        row = [method]
        if view in ("summary", "both"):
            scores = aggregate(metrics)
            row += [scores[k] for k in ("EQ", "MU", "LQ", "AVG")]
        if view in ("detail", "both"):
            row += [metrics.get(key) for _, key in columns]
        rows.append(row)
    return rows


def markdown_table(header, rows):
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    line = lambda cells: (
        "| "
        + " | ".join(
            str(c).ljust(w) if i == 0 else str(c).rjust(w)
            for i, (c, w) in enumerate(zip(cells, widths))
        )
        + " |"
    )
    sep = "|" + "|".join(
        ("-" * (w + 1) + ":") if i else ("-" * (w + 2)) for i, w in enumerate(widths)
    ) + "|"
    return "\n".join([line(header), sep] + [line(r) for r in rows])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--eval-root", type=Path, default=EVAL_ROOT)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--models", nargs="+", choices=tuple(MODELS), default=list(MODELS))
    parser.add_argument(
        "--view",
        choices=("summary", "detail", "both"),
        default="summary",
        help="summary: EQ/MU/LQ/AVG only; detail: raw metrics only; both: side by side",
    )
    parser.add_argument("--format", choices=("markdown", "csv"), default="markdown")
    parser.add_argument("--digits", type=int, default=3, help="decimal places for Markdown detail scores")
    parser.add_argument("--output", type=Path, help="write to this file instead of stdout")
    return parser.parse_args()


def main():
    args = parse_args()
    runs = load_runs(args.eval_root)
    columns = CORE_COLUMNS + JUDGE_COLUMNS
    summary_columns = SUMMARY_COLUMNS if args.view in ("summary", "both") else []
    show_detail = args.view in ("detail", "both")
    detail_columns = [name for name, _ in columns] if show_detail else []
    header = ["Method", *summary_columns, *detail_columns]
    markdown_digits = [1] * len(summary_columns) + [args.digits] * len(detail_columns)
    csv_scales = [1] * len(summary_columns)
    if show_detail:
        csv_scales += [100] * len(CORE_COLUMNS) + [1] * len(JUDGE_COLUMNS)

    out = []
    csv_rows = [["Split", "Model", *header]]
    for split in args.splits:
        for model_key in args.models:
            entries = runs.get((split, model_key))
            if not entries:
                continue
            rows = build_rows(entries, columns, args.view)
            for method, *values in rows:
                csv_scores = [fmt_csv(value, scale) for value, scale in zip(values, csv_scales)]
                csv_rows.append([split, MODELS[model_key], method, *csv_scores])
            if args.format == "markdown":
                markdown_rows = [
                    [method, *(fmt(value, digits) for value, digits in zip(values, markdown_digits))]
                    for method, *values in rows
                ]
                out.append(f"### {MODELS[model_key]} — {split}\n")
                out.append(markdown_table(header, markdown_rows) + "\n")

    if args.format == "csv":
        csv_path = args.output
    elif args.output:
        csv_path = args.output.with_suffix(".csv")
        if csv_path == args.output:
            csv_path = args.output.with_suffix(".results.csv")
    else:
        csv_path = Path("summary_results.csv")

    if csv_path is None:
        csv.writer(sys.stdout).writerows(csv_rows)
    else:
        with csv_path.open("w", encoding="utf-8", newline="") as sink:
            csv.writer(sink).writerows(csv_rows)

    if args.format == "csv":
        return
    text = "\n".join(out) if out else "No TOFU_SUMMARY.json files matched.\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text)


if __name__ == "__main__":
    main()
