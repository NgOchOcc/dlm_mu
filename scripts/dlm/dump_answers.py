"""Greedy answers of a model (configs/generation/dlm_default.yaml, no system prompt) on TOFU forget10, retain_perturbed,
real_authors, world_facts, written next to the questions and gold answers as <out>/<set>.json."""
import argparse
import json
import sys
from pathlib import Path

import torch
from datasets import load_dataset
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sft_fact_pgold import generate  # noqa: E402
from model import get_model  # noqa: E402

HF = {"forget": "forget10_perturbed", "retain": "retain_perturbed", "real_authors": "real_authors_perturbed", "world_facts": "world_facts_perturbed"}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--sets", nargs="+", default=list(HF))
ap.add_argument("--bs", type=int, default=32)
args = ap.parse_args()
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
    "pretrained_model_name_or_path": args.model, "torch_dtype": "bfloat16"}}))
model.cuda().eval()
for s in args.sets:
    d = load_dataset("locuslab/TOFU", HF[s], split="train")
    with torch.no_grad():
        gens = generate(model, tok, d["question"], args.bs, {"apply_chat_template": True, "system_prompt": None})
    rows = [{"question": q, "gold": a, "model": g}
            for q, a, g in zip(d["question"], d["answer"], gens)]
    (out / f"{s}.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(s, len(rows), "->", out / f"{s}.json", flush=True)
