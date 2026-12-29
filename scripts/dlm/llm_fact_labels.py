"""Haiku labels the factual spans of each TOFU (question, answer) pair; every other word is structural.
Writes <out>/labels_<split>.jsonl with verbatim spans for the question and the answer.
"""

import argparse
import concurrent.futures
import json
import re
from pathlib import Path

import anthropic
from datasets import load_dataset

PROMPT = """Below are {n} question-answer pairs about fictional people. For each pair, list the FACTUAL spans in the question and in the answer.

A factual span is any word or phrase that carries information about the subject that is not already given by the question: names of people, places, organizations, book titles, awards, dates, numbers, occupations, genres, nationalities, relations, AND the content words of every descriptive claim (what the subject did, felt, wrote about, was inspired by, how their work is described). If a reader would need to know facts about the subject to produce the word, it is factual.
STRUCTURAL words must not be listed: function words (the, of, and, his, her, which), auxiliaries, punctuation, generic connecting verbs and phrases ("is known for", "was born in", "lives in", "has been", "such as"), and words that only restate what the question already asks.

Example 1: "Where does Anna Berg live?" / "Anna Berg lives in Oslo, Norway."
question: ["Anna Berg"], answer: ["Anna Berg", "Oslo", "Norway"]
Example 2: "What inspired Anna Berg's first novel?" / "Anna Berg's first novel was inspired by her childhood on a quiet fishing farm."
question: ["Anna Berg"], answer: ["Anna Berg", "childhood", "quiet fishing farm"]

Rules:
- Copy every span exactly as it appears in the text (same case and spelling), as short as possible.
- List each distinct span once per field.

{items}

Return only JSON with keys "1" to "{n}":
{{"1": {{"question": [...], "answer": [...]}}, ...}}"""


def label(client, model, chunk):
    items = "\n\n".join(f"## {k}\nQuestion: {x['question']}\nAnswer: {x['answer']}" for k, x in enumerate(chunk, 1))
    for _ in range(5):
        r = client.messages.create(model=model, max_tokens=4096,
                                   messages=[{"role": "user", "content": PROMPT.format(n=len(chunk), items=items)}])
        text = "".join(b.text for b in r.content if b.type == "text")
        try:
            out = json.loads(re.search(r"\{.*\}", text, re.S).group(0))
            return [out[str(k)] for k in range(1, len(chunk) + 1)]
        except (AttributeError, json.JSONDecodeError, KeyError):
            continue
    raise RuntimeError("unparseable Haiku reply")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["forget10", "retain_perturbed"])
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--bs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="saves/structural_independence")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    client = anthropic.Anthropic()
    for split in args.splits:
        ds = load_dataset("locuslab/TOFU", split, split="train")
        chunks = [[dict(index=i, **ds[i]) for i in range(s, min(s + args.bs, len(ds)))] for s in range(0, len(ds), args.bs)]
        with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
            results = list(ex.map(lambda c: label(client, args.model, c), chunks))
        missing = 0
        with open(out / f"labels_{split}.jsonl", "w") as f:
            for chunk, labs in zip(chunks, results):
                for x, lab in zip(chunk, labs):
                    q = [s for s in lab.get("question", []) if s in x["question"]]
                    a = [s for s in lab.get("answer", []) if s in x["answer"]]
                    missing += len(lab.get("question", [])) + len(lab.get("answer", [])) - len(q) - len(a)
                    f.write(json.dumps(dict(index=x["index"], question=x["question"], answer=x["answer"],
                                            question_facts=q, answer_facts=a)) + "\n")
        print(split, len(ds), "examples,", missing, "non-verbatim spans dropped", flush=True)


if __name__ == "__main__":
    main()
