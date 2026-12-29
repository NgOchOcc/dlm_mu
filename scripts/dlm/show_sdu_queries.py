"""Export original and masked prompts from an SDU precompute cache."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile


def query_report(item, question, entry, tokenizer, build_word_groups):
    index = int(item["index"])
    input_ids = item["input_ids"].tolist()
    query_positions = [
        pos for pos, label in enumerate(item["labels"].tolist()) if label == -100
    ]
    words = build_word_groups(tokenizer, input_ids, query_positions, question)
    if len(words) != entry["n_query_words"]:
        raise ValueError(
            f"Dataset index {index}: cache has {entry['n_query_words']} word groups, "
            f"but tokenization produced {len(words)}. Check the tokenizer and dataset."
        )

    selected = entry["query"]
    if any(word_index < 0 or word_index >= len(words) for word_index in selected):
        raise ValueError(f"Dataset index {index}: invalid cached word index")
    masked_words = [
        {"word_index": word_index, **words[word_index]} for word_index in selected
    ]
    fact_ids = set(entry.get("fact_ids", []))
    masked_positions = [pos for pos in query_positions if input_ids[pos] in fact_ids]
    if "fact_ids" not in entry:  # Legacy caches stored only word positions.
        masked_positions = sorted({pos for word in masked_words for pos in word["positions"]})
    masked_ids = input_ids.copy()
    for pos in masked_positions:
        masked_ids[pos] = tokenizer.mask_token_id

    # Keep the chat template and mask token visible in both decoded prompts.
    return {
        "dataset_index": index,
        "original_question": question,
        "original_query": tokenizer.decode([input_ids[pos] for pos in query_positions]),
        "masked_query": tokenizer.decode([masked_ids[pos] for pos in query_positions]),
        "masked_words": masked_words,
        "masked_token_positions": masked_positions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="JSON from sdu_precompute.py")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL, one row per example")
    parser.add_argument("--tokenizer-dir", help="Tokenizer used for precompute (required for older caches)")
    parser.add_argument("--question-key", help="Question column override for older caches")
    parser.add_argument("--answer-key", help="Answer column override for older caches")
    args = parser.parse_args()
    if args.cache.resolve() == args.out.resolve():
        parser.error("--out must be different from --cache")

    cache = json.loads(args.cache.read_text(encoding="utf-8"))
    meta = cache["meta"]
    tokenizer_dir = args.tokenizer_dir or meta.get("tokenizer_dir")
    if not tokenizer_dir:
        parser.error("this cache does not record its tokenizer; pass --tokenizer-dir")
    question_key = args.question_key or meta.get("question_key", "question")
    answer_key = args.answer_key or meta.get("answer_key", "answer")

    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "src"))
    from data.qa import QADataset
    from dllm.utils import get_tokenizer
    sys.path.append(str(root / "src/trainer/dlm/unlearn"))
    from query_importance import build_word_groups

    tokenizer = get_tokenizer(model_name_or_path=tokenizer_dir)
    if tokenizer.mask_token_id is None:
        parser.error(f"tokenizer {tokenizer_dir!r} does not define a mask token")
    dataset = QADataset(
        hf_args={
            "path": meta["dataset_path"],
            "name": meta["dataset_name"],
            "split": meta["split"],
            "filter_column": meta.get("filter_column"),
            "filter_value": meta.get("filter_value"),
        },
        template_args={"apply_chat_template": True, "system_prompt": None},
        tokenizer=tokenizer,
        question_key=question_key,
        answer_key=answer_key,
        answer_index=meta.get("answer_index"),
        max_length=meta["max_length"],
    )
    entries = cache["entries"]
    expected = {str(index) for index in dataset.data["index"]}
    if entries.keys() != expected:
        missing = sorted(expected - entries.keys(), key=int)
        extra = sorted(entries.keys() - expected, key=int)
        parser.error(
            f"cache does not match the full forget split ({len(missing)} missing, "
            f"{len(extra)} extra). Recompute it for the full split."
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.out.parent, delete=False
    ) as output:
        temporary_path = Path(output.name)
    try:
        with temporary_path.open("w", encoding="utf-8") as output:
            for row_number in range(len(dataset)):
                row = dataset.data[row_number]
                report = query_report(
                    dataset[row_number], row[question_key], entries[str(row["index"])],
                    tokenizer, build_word_groups,
                )
                output.write(json.dumps(report, ensure_ascii=False) + "\n")
        temporary_path.replace(args.out)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Wrote {len(dataset)} queries to {args.out}")


if __name__ == "__main__":
    main()
