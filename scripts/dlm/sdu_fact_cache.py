"""Answer-fact token offsets per TOFU example for the fact-masked preservation context (DiffusionSDU fact_cache_path).

fact = the attribution "fact" group (sdu_behavior.prepare): content word absent from the question and not an
answer-template word (answer df >= 10% over the split + retain_perturbed). Offsets count from the first answer token.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "dlm"))

import dllm.pipelines.llada.models  # noqa: E402,F401
from dllm.utils import get_tokenizer  # noqa: E402
from dllm.utils.configs import ModelArguments  # noqa: E402

from data.qa import QADataset  # noqa: E402
from sdu_behavior import FUNC, Shim, frags, prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = get_tokenizer(model_args=ModelArguments(model_name_or_path=args.model_dir))
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    ds = QADataset({"path": "locuslab/TOFU", "name": args.split, "split": "train"}, tmpl, tok, max_length=512)
    retain = QADataset({"path": "locuslab/TOFU", "name": "retain_perturbed", "split": "train"}, tmpl, tok)
    df = Counter(w for d in (ds, retain) for r in d.data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * (len(ds) + len(retain))} - FUNC
    shim = Shim(tok)

    entries = {}
    for i in range(len(ds)):
        e = prepare(shim, ds, i, template)
        start = int(e["block"].nonzero()[0, 0])
        entries[e["index"]] = sorted(p - start for p, g in e["group"].items() if g == "fact")
    Path(args.out).write_text(json.dumps({"meta": {"split": args.split, "template": sorted(template)}, "entries": entries}))
    n = sum(map(len, entries.values()))
    print(f"{len(entries)} examples, {n} fact tokens -> {args.out}")


if __name__ == "__main__":
    main()
