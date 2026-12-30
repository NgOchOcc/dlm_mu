"""Validate an RWKU QA corpus and report its training scope or single subject."""

import argparse
import json
from pathlib import Path


def read_subjects(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("expected a nonempty JSON array")

    subjects = set()
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or not all(
            isinstance(row.get(key), str) and row[key].strip()
            for key in ("question", "answer", "subject")
        ):
            raise ValueError(f"row {index} needs question, answer and subject strings")
        subjects.add(row["subject"])
    return subjects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", choices=("setting", "subject"))
    parser.add_argument("corpus", type=Path)
    args = parser.parse_args()

    try:
        subjects = read_subjects(args.corpus)
        if args.field == "subject":
            if len(subjects) != 1:
                raise ValueError("expected exactly one target subject")
            print(next(iter(subjects)))
        else:
            print("single" if len(subjects) == 1 else "batch")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.corpus}: {error}\n")


if __name__ == "__main__":
    main()
