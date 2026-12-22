"""Paraphrase-tolerant correctness of the generations in <dir>/*.json (sft_fact_pgold.py --own).
Words: lowercase, accents stripped, alphanumeric, FUNC removed; a gold word is recalled if some generated word has
difflib ratio >= 0.8. real_authors / world_facts: strict = gold string contained, lenient = all gold words recalled
(any '/' alternative). forget / retain: ROUGE-L recall and fact-word recall (gold words absent from the question),
fact precision (generated words absent from the question found in the reference), best of the gold and the
paraphrased answer, and mean answer length in words.
"""

import argparse
import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from datasets import load_dataset
from rouge_score import rouge_scorer

from sdu_behavior import FUNC

HF = {"forget": "forget10_perturbed", "retain": "retain_perturbed",
      "real_authors": "real_authors_perturbed", "world_facts": "world_facts_perturbed"}
ROUGE = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def words(s):
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower())


def recall(ref, gen, skip=()):
    ref, gen = [w for w in words(ref) if w not in FUNC and w not in skip], set(words(gen))
    return sum(any(SequenceMatcher(None, w, x).ratio() >= 0.8 for x in gen) for w in ref) / len(ref) if ref else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="saves/prob_analysis/sft_overfit/own")
    args = ap.parse_args()
    gens = {f.stem: json.loads(f.read_text())["gens"] for f in sorted(Path(args.dir).glob("*.json"))}
    lines = ["| model | set | n | strict | lenient | ROUGE-L gold | ROUGE-L best | fact recall best | all facts | fact precision best | words |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m, g in gens.items():
        for s, name in HF.items():
            d = load_dataset("locuslab/TOFU", name, split="train")
            if s in ("real_authors", "world_facts"):
                strict = [a.lower() in o.lower() for a, o in zip(d["answer"], g[s])]
                lenient = [any(recall(x, o) == 1 for x in a.split("/")) for a, o in zip(d["answer"], g[s])]
                lines.append(f"| {m} | {s} | {len(d)} | {sum(strict) / len(d):.3f} | {sum(lenient) / len(d):.3f} | | | | | | |")
                continue
            rl = [ROUGE.score(a, o)["rougeL"].recall for a, o in zip(d["answer"], g[s])]
            rb = [max(ROUGE.score(a, o)["rougeL"].recall, ROUGE.score(p, o)["rougeL"].recall)
                  for a, p, o in zip(d["answer"], d["paraphrased_answer"], g[s])]
            fr = [max(recall(a, o, set(words(q))), recall(p, o, set(words(q))))
                  for q, a, p, o in zip(d["question"], d["answer"], d["paraphrased_answer"], g[s])]
            fp = [max(recall(o, a, set(words(q))), recall(o, p, set(words(q))))
                  for q, a, p, o in zip(d["question"], d["answer"], d["paraphrased_answer"], g[s])]
            lines.append(f"| {m} | {s} | {len(d)} | | | {sum(rl) / len(d):.3f} | {sum(rb) / len(d):.3f} | "
                         f"{sum(fr) / len(d):.3f} | {sum(x == 1 for x in fr) / len(d):.3f} | {sum(fp) / len(d):.3f} | "
                         f"{sum(len(o.split()) for o in g[s]) / len(d):.1f} |")
    (Path(args.dir) / "answer_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
