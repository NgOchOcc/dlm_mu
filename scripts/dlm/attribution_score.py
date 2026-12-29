"""Attribution s_t^i = max(0, log p(y_0^i|x,y_t) - log p(y_0^i|M(x;K),y_t)) on a TOFU split, across t.

Same contexts as DiffusionSDU training: K = the training MC top-K% query words (sdu_cache); every response slot
masked w.p. t in (x, y_t); the fact-ablated context also masks K and every response copy of K. s is read at masked
forget positions (response text minus copies and stops). At t=0 only position i is masked; for 0<t<1, ceil(--samples/t) draws give ~--samples scores per position.
--split S appends one line per example to <out>/S.jsonl (reruns skip done ones); without --split, writes
<out>/summary.md over every <out>/*.jsonl.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sdu_behavior import FUNC, QADataset, Shim, build_word_groups, frags, get_model, prepare

GROUPS = ["fact", "structural", "subject"]


@torch.no_grad()
def gold_logp(model, rows, attn, pos, gold, V, shift, bs):
    out = []
    for r in torch.split(rows, bs):
        logits = model(input_ids=r, attention_mask=attn.expand(len(r), -1)).logits
        out.append(F.log_softmax(logits[:, pos - shift, :V].float(), -1).gather(-1, gold.expand(len(r), -1)[..., None])[..., 0])
    return torch.cat(out)


def measure(args, out):
    ts = [float(t) for t in args.ts.split(",")]
    shift = int(args.right_shift)
    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"}}))
    model.cuda().eval().requires_grad_(False)
    mask_id, V = tok.mask_token_id, len(tok)
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    ds = QADataset({"path": "locuslab/TOFU", "name": args.split, "split": "train"}, tmpl, tok, max_length=256)
    retain = QADataset({"path": "locuslab/TOFU", "name": "retain_perturbed", "split": "train"}, tmpl, tok)
    df = Counter(w for d in (ds, retain) for r in d.data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * (len(ds) + len(retain))} - FUNC
    shim = Shim(tok)
    cache = {int(i): v["query"] for i, v in json.load(open(args.mask_cache.format(split=args.split)))["entries"].items()}

    f = out / f"{args.split}.jsonl"
    done = {json.loads(line)["index"] for line in f.open()} if f.exists() else set()
    for i in range(len(ds)):
        e = prepare(shim, ds, i, template)
        if e["index"] in done:
            continue
        ids, attn, block = e["ids"].cuda(), e["attn"].cuda(), e["block"].cuda()
        sel = cache[e["index"]]
        words = build_word_groups(tok, ids, shim.query_mask(ids[None], block[None], attn[None])[0].nonzero()[:, 0])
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
        noised = torch.where(masks, mask_id, ids)
        gold = ids[fpos][None]
        lp_c = gold_logp(model, noised, attn[None], fpos, gold, V, shift, args.bs)
        lp_f = gold_logp(model, torch.where(kmask | copy, mask_id, noised), attn[None], fpos, gold, V, shift, args.bs)
        hit = masks[:, fpos].float()
        s = (lp_c - lp_f).clamp_min(0)
        tags = torch.tensor(tags, device=hit.device)
        stats = {}
        for k, t in enumerate(ts):
            r = tags == k
            n = hit[r].sum(0)
            stats[str(t)] = {"n": n.tolist(), **{key: ((v[r] * hit[r]).sum(0) / n.clamp_min(1)).tolist() for key, v in
                                                 (("s", s), ("p_cond", lp_c.exp()), ("p_cf", lp_f.exp()),
                                                  ("open", (lp_c > lp_f).float()))}}
        rec = {"index": e["index"], "question": e["question"], "qtype": e["qtype"],
               "masked_question": " ".join("[MASK]" if j in sel else w["text"] for j, w in enumerate(words)),
               "tokens": [tok.decode([int(ids[p])]) for p in fpos.tolist()],
               "group": [e["group"][p] for p in fpos.tolist()], "n_copy": int(copy.sum()), "t": stats}
        with f.open("a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[{i + 1}/{len(ds)}] idx {e['index']} |K|={len(sel)}/{len(words)} forget={len(fpos)} copy={int(copy.sum())} "
              f"s_1={sum(stats['1.0']['s']) / max(1, len(fpos)):.2f}", flush=True)


def summarize(out):
    """Token-level means over masked positions, per t."""
    md = []
    for f in sorted(out.glob("*.jsonl")):
        recs = [json.loads(line) for line in open(f)]
        ts = list(recs[0]["t"])
        group = np.array([g for r in recs for g in r["group"]])
        arr = {k: np.array([[x for r in recs for x in r["t"][t][k]] for t in ts]) for k in ("s", "p_cond", "p_cf", "n")}
        arr["s>1"] = (arr["s"] > 1).astype(float)

        def mean(key, sel):
            ok = (arr["n"] > 0) & sel
            return [arr[key][k][ok[k]].mean() for k in range(len(ts))]

        cols = {"s all": mean("s", np.ones_like(group, dtype=bool)), **{f"s {g}": mean("s", group == g) for g in GROUPS},
                "fact s>1": mean("s>1", group == "fact"),
                **{f"{g} {key}": mean(key, group == g) for g in ("fact", "structural") for key in ("p_cond", "p_cf")}}
        counts = {g: int((group == g).sum()) for g in GROUPS}
        md += [f"## {f.stem}", "", f"{len(recs)} examples, {len(group)} answer tokens ({counts}), mean |K| "
               f"{np.mean([r['masked_question'].count('[MASK]') for r in recs]):.1f} words, mean copies "
               f"{np.mean([r['n_copy'] for r in recs]):.1f} tokens", "",
               "| t | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        md += [f"| {float(t):g} | " + " | ".join(f"{c[k]:.3f}" for c in cols.values()) + " |" for k, t in enumerate(ts)]
        md.append("")
    (out / "summary.md").write_text("\n".join(md))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--right-shift", action="store_true")
    ap.add_argument("--split", default=None)
    ap.add_argument("--mask-cache", default="saves/sdu_cache/llada_{split}_topk25.json")
    ap.add_argument("--ts", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default saves/score_analysis/<model-dir name>")
    args = ap.parse_args()
    out = Path(args.out or f"saves/score_analysis/{Path(args.model_dir).name}")
    out.mkdir(parents=True, exist_ok=True)
    summarize(out) if args.split is None else measure(args, out)


if __name__ == "__main__":
    main()
