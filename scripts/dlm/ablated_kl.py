"""E_{D_f,t,y_t,i} KL(p_theta0,t^i(.|M(x;K),y_t) || p_theta,t^i(.|M(x;K),y_t)) on fact vs structural forget tokens.

Same fact-ablated context as DiffusionSDU training, with K read from the run's mask cache: every response slot
masked w.p. t (t=0: only position i), then K and every response copy of K masked; KL over the full vocabulary at
masked forget positions (answer text minus copies and stops). Groups follow sdu_behavior.py. One jsonl line per example (per-position
mean KL at each t); summary.md averages positions within an example, then examples, and E_t is the trapezoid over t.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "dlm"))

from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.unlearn.query_importance import build_word_groups  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning as SU  # noqa: E402
from sdu_behavior import FUNC, Shim, frags, prepare  # noqa: E402

GROUPS = ["fact", "structural", "subject"]


class CopyShim(Shim):
    response_query_fact_mask = SU.response_query_fact_mask


def load(path):
    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
    return model.cuda().eval().requires_grad_(False), tok


@torch.no_grad()
def kl_rows(teacher, student, rows, attn, pos, V, bs):
    out = []
    for r in torch.split(rows, bs):
        a = attn.expand(len(r), -1)
        lp0 = F.log_softmax(teacher(input_ids=r, attention_mask=a).logits[:, pos, :V].float(), -1)
        lp = F.log_softmax(student(input_ids=r, attention_mask=a).logits[:, pos, :V].float(), -1)
        out.append((lp0.exp() * (lp0 - lp)).sum(-1))
    return torch.cat(out)


def summarize(path):
    recs = [json.loads(line) for line in path.open()]
    ts = list(recs[0]["t"])
    counts = Counter(g for r in recs for g in r["group"])
    cols = ["all"] + GROUPS
    table = {c: [] for c in cols}
    for t in ts:
        for c in cols:
            ex = []
            for r in recs:
                st = r["t"][t]
                v = [k for k, n, g in zip(st["kl"], st["n"], r["group"]) if n > 0 and c in ("all", g)]
                if v:
                    ex.append(np.mean(v))
            table[c].append(np.mean(ex))
    x = np.array([float(t) for t in ts])
    md = [f"{len(recs)} examples, forget tokens {dict(counts)}, mean |K| "
          f"{np.mean([r['masked_question'].count('[MASK]') for r in recs]):.1f} words", "",
          "KL(p_theta0 || p_theta) under M(x;K), nats; per-example mean over positions, then mean over examples", "",
          "| t | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    md += [f"| {x[i]:g} | " + " | ".join(f"{table[c][i]:.4f}" for c in cols) + " |" for i in range(len(ts))]
    trap = {c: float(np.sum((np.array(table[c][1:]) + np.array(table[c][:-1])) / 2 * np.diff(x))) for c in cols}
    md.append("| **E_t** | " + " | ".join(f"**{trap[c]:.4f}**" for c in cols) + " |")
    return "\n".join(md) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs")
    ap.add_argument("--student", required=True)
    ap.add_argument("--mask-cache", required=True)
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--ts", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ts = [float(t) for t in args.ts.split(",")]

    teacher, tok = load(args.teacher)
    student, _ = load(args.student)
    mask_id, V = tok.mask_token_id, len(tok)
    cache = {int(k): v["query"] for k, v in json.load(open(args.mask_cache))["entries"].items()}

    tmpl = {"apply_chat_template": True, "system_prompt": None}
    ds = QADataset({"path": "locuslab/TOFU", "name": args.split, "split": "train"}, tmpl, tok, max_length=512)
    retain = QADataset({"path": "locuslab/TOFU", "name": "retain_perturbed", "split": "train"}, tmpl, tok)
    df = Counter(w for d in (ds, retain) for r in d.data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * (len(ds) + len(retain))} - FUNC
    shim = CopyShim(tok)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    jl = out / "kl.jsonl"
    done = {json.loads(line)["index"] for line in jl.open()} if jl.exists() else set()
    for i in range(len(ds)):
        e = prepare(shim, ds, i, template)
        if e["index"] in done:
            continue
        ids, attn, block = e["ids"].cuda(), e["attn"].cuda(), e["block"].cuda()
        sel = cache[e["index"]]
        qpos = SU.query_mask(shim, ids[None], block[None], attn[None])[0].nonzero()[:, 0]
        words = build_word_groups(tok, ids, qpos)
        kmask = torch.zeros_like(block)
        for w in sel:
            kmask[words[w]["positions"]] = True
        copy = shim.response_query_fact_mask(ids[None], block[None], kmask[None])[0]
        fpos = (block & ~copy & ~e["stops"].cuda()).nonzero()[:, 0]

        gen = torch.Generator().manual_seed(args.seed + e["index"])
        masks, tags = [], []
        for k, t in enumerate(ts):
            if t == 0:
                for p in fpos:
                    m = torch.zeros_like(block)
                    m[p] = True
                    masks.append(m), tags.append(k)
            else:
                for _ in range(1 if t == 1 else math.ceil(args.samples / t)):
                    masks.append((torch.rand(len(ids), generator=gen).cuda() < t) & block), tags.append(k)
        masks = torch.stack(masks)
        cf = torch.where(masks | kmask | copy, mask_id, ids)
        kl = kl_rows(teacher, student, cf, attn[None], fpos, V, args.bs)
        hit = masks[:, fpos].float()
        tags = torch.tensor(tags, device=hit.device)
        stats = {}
        for k, t in enumerate(ts):
            r = tags == k
            n = hit[r].sum(0)
            stats[str(t)] = {"n": n.tolist(), "kl": ((kl[r] * hit[r]).sum(0) / n.clamp_min(1)).tolist()}
        rec = {"index": e["index"], "question": e["question"], "qtype": e["qtype"],
               "masked_question": " ".join("[MASK]" if j in sel else w["text"] for j, w in enumerate(words)),
               "tokens": [tok.decode([int(ids[p])]) for p in fpos.tolist()],
               "group": [e["group"][p] for p in fpos.tolist()], "n_copy": int(copy.sum()), "t": stats}
        with jl.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(ds)}] idx {e['index']} |K|={len(sel)}/{len(words)} forget={len(fpos)} "
              f"kl_1={sum(stats['1.0']['kl']) / max(1, len(fpos)):.3f}", flush=True)

    summary = summarize(jl)
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
