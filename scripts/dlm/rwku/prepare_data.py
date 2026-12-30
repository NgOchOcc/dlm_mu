"""Export RWKU's synthetic forget corpus as TOFU-style question/answer rows."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote
from urllib.request import urlopen

RWKU_URL = (
    "https://huggingface.co/datasets/jinzhuoran/RWKU/resolve/"
    "d72f493d481d1b0a9bdc6e869d32baeffad8904f"
)


def load_public_json(filename):
    with urlopen(f"{RWKU_URL}/{quote(filename)}", timeout=60) as response:
        return json.load(response)


def target_sources(source_dir):
    if source_dir is None:
        return {
            row["target"]: index
            for index, row in enumerate(load_public_json("All/intro.json"), start=1)
        }

    targets = {}
    for directory in source_dir.iterdir():
        index, _, name = directory.name.partition("_")
        if directory.is_dir() and index.isdecimal() and name:
            targets[name.replace("_", " ")] = int(index)
    return targets


def convert_pairs(rows, subject):
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{subject!r}: expected a nonempty JSON array of training pairs")
    converted = []
    for row in rows:
        if not isinstance(row, dict) or row.get("subject") != subject:
            raise ValueError(f"Expected each training pair to have subject {subject!r}")
        question, response = row.get("prompt"), row.get("response")
        answer = response[1] if isinstance(response, list) and len(response) == 2 else None
        if not all(isinstance(text, str) and text.strip() for text in (question, answer)):
            raise ValueError(f"{subject!r}, row {row.get('id')!r}: invalid RWKU pair")
        converted.append({"question": question, "answer": answer, "subject": subject})
    return converted


def prepare_subject(source_dir, index, subject):
    relative = f"{index}_{subject.replace(' ', '_')}/pair.json"
    if source_dir is None:
        rows = load_public_json(f"Target/{relative}")
    else:
        rows = json.loads((source_dir / relative).read_text(encoding="utf-8"))
    return convert_pairs(rows, subject)


def write_dataset(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    output = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            json.dump(rows, output, ensure_ascii=False, indent=2)
            output.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"{path}: {len(rows)} examples")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--subject", action="append", help="Exact name; repeatable")
    selection.add_argument("--first", type=int, help="Export the first N targets separately")
    selection.add_argument("--batch-size", type=int, choices=(10, 20, 30, 40, 50))
    parser.add_argument("--source-dir", type=Path, help="RWKU's processed data/RWKU/Target directory")
    parser.add_argument("--output-dir", type=Path, default=Path("data/rwku_tofu"))
    args = parser.parse_args()

    try:
        targets = target_sources(args.source_dir)
        if args.subject:
            missing = set(args.subject) - targets.keys()
            if missing:
                raise ValueError(f"Unknown targets: {', '.join(sorted(missing))}")
            subjects = list(dict.fromkeys(args.subject))
        else:
            count = args.batch_size or args.first
            subjects = sorted(targets, key=targets.__getitem__)[:count]
            if len(subjects) != count or count < 1 or any(
                targets[subject] != index for index, subject in enumerate(subjects, start=1)
            ):
                raise ValueError(f"Source must contain all targets numbered 1 through {count}")

        if args.batch_size:
            rows = []
            for subject in subjects:
                rows.extend(prepare_subject(args.source_dir, targets[subject], subject))
            write_dataset(args.output_dir / "Batch" / f"1-{args.batch_size}.json", rows)
        else:
            for subject in subjects:
                index = targets[subject]
                name = f"{index:03d}_{subject.replace(' ', '_')}.json"
                rows = prepare_subject(args.source_dir, index, subject)
                write_dataset(args.output_dir / "Target" / name, rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"RWKU data: {error}\n")


if __name__ == "__main__":
    main()
