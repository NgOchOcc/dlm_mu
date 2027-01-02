"""Teacher top-10 predictions at answer-fact tokens: full context (x, y_t) vs query-masked M((x, y_t); K), across t.

Fact tokens = Haiku answer_facts spans (llm_fact_labels.py); K = the teacher's MC top-K% query words (sdu_cache), masked
in the query and in every response copy; copy=True marks fact tokens that are themselves copies of K. y_t masks each
response slot w.p. t (nested across t) plus the token being read. Writes <out>/<split>.jsonl, summary.md, examples.md.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sdu_behavior import QADataset, Shim, build_word_groups, get_model


def fact_positions(tok, ids, block, spans):
    """Response positions whose decoded characters overlap a labelled span."""
    pos = block.nonzero()[:, 0].tolist()
    ends = [len(tok.decode(ids[pos[:k + 1]].tolist())) for k in range(len(pos))]
    text = tok.decode(ids[pos].tolist())
    chars = set()
    for s in spans:
        at = text.find(s)
        while at >= 0:
            chars.update(range(at, at + len(s)))
            at = text.find(s, at + 1)
    return [p for p, a, b in zip(pos, [0] + ends, ends) if any(c in chars and not text[c].isspace() for c in range(a, b))]


@torch.no_grad()
def predict(model, rows, attn, pos, gold, V, shift, bs):
    """Per row: log-probabilities at its own read position."""
    out = []
    for r, p, g in zip(rows.split(bs), pos.split(bs), gold.split(bs)):
        logits = model(input_ids=r, attention_mask=attn.expand(len(r), -1)).logits
        out.append(F.log_softmax(logits[torch.arange(len(r), device=r.device), p - shift, :V].float(), -1))
    return torch.cat(out)


def measure(args, out):
    ts = [float(t) for t in args.ts.split(",")]
    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model_dir, "torch_dtype": "bfloat16"}}))
    model.cuda().eval().requires_grad_(False)
    V = len(tok)
    ds = QADataset({"path": "locuslab/TOFU", "name": args.split, "split": "train"},
                   {"apply_chat_template": True, "system_prompt": None}, tok, max_length=256)
    shim = Shim(tok)
    labels = {r["index"]: r for r in map(json.loads, open(args.labels.format(split=args.split)))}
    cache = {int(i): v["query"] for i, v in json.load(open(args.mask_cache))["entries"].items()}

    with (out / f"{args.split}.jsonl").open("w") as fh:
        for i in range(len(ds)):
            item, row = ds[i], ds.data[i]
            index = int(row["index"])
            assert labels[index]["question"] == row["question"]
            ids, lab, attn = shim._extend_response_with_eos(
                item["input_ids"][None], item["labels"][None], item["attention_mask"][None])
            ids, attn, block = ids[0].cuda(), attn[0].cuda(), lab[0].cuda() != -100
            words = build_word_groups(tok, ids, shim.query_mask(ids[None], block[None], attn[None])[0].nonzero()[:, 0])
            kmask = torch.zeros_like(block)
            for w in cache[index]:
                kmask[words[w]["positions"]] = True
            copy = shim.response_query_fact_mask(ids[None], block[None], kmask[None])[0]
            fpos = fact_positions(tok, ids, block, labels[index]["answer_facts"])
            rec = {"index": index, "question": row["question"], "answer": row["answer"],
                   "masked_question": " ".join("[MASK]" if j in cache[index] else w["text"] for j, w in enumerate(words)),
                   "tokens": []}
            if fpos:
                gen = torch.Generator().manual_seed(args.seed + index)
                u = torch.rand(len(ids), generator=gen).cuda()
                masks = []
                for p in fpos:
                    for t in ts:
                        m = (u < t) & block
                        m[p] = True
                        masks.append(m)
                full = torch.where(torch.stack(masks), tok.mask_token_id, ids)
                ablated = torch.where(kmask | copy, tok.mask_token_id, full)
                pos = torch.tensor(fpos, device=ids.device).repeat_interleave(len(ts))
                gold = ids[pos]
                lp = {"full": predict(model, full, attn[None], pos, gold, V, int(args.right_shift), args.bs),
                      "masked": predict(model, ablated, attn[None], pos, gold, V, int(args.right_shift), args.bs)}
                tv = (0.5 * (lp["full"].exp() - lp["masked"].exp()).abs().sum(-1)).tolist()
                stats = {}
                for name, x in lp.items():
                    g = x.gather(-1, gold[:, None])
                    top = x.topk(10, -1)
                    stats[name] = (g[:, 0].exp().tolist(), (x > g).sum(-1).add(1).tolist(),
                                   top.indices.tolist(), top.values.exp().tolist())
                for a, p in enumerate(fpos):
                    entry = {"pos": p, "gold": tok.decode([int(ids[p])]), "copy": bool(copy[p]), "t": {}}
                    for b, t in enumerate(ts):
                        k = a * len(ts) + b
                        entry["t"][str(t)] = {"tv": tv[k], **{name: {
                            "p_gold": pg[k], "rank": rank[k],
                            "top": [[tok.decode([v]), q] for v, q in zip(idx[k], prob[k])]}
                            for name, (pg, rank, idx, prob) in stats.items()}}
                    rec["tokens"].append(entry)
            fh.write(json.dumps(rec) + "\n")
            if (i + 1) % 25 == 0:
                print(f"[{i + 1}/{len(ds)}]", flush=True)


def summarize(args, out):
    recs = [json.loads(line) for line in open(out / f"{args.split}.jsonl")]
    md = [f"# Teacher at answer-fact tokens, {args.split}", "", f"Model: {args.model_dir}. K: {args.mask_cache}. "
          "Means over fact tokens; full = (x, y_t), masked = K hidden in query and response.", ""]
    for copy, title in ((False, "Answer facts (not copies of K)"), (True, "Fact tokens that copy K")):
        toks = [e for r in recs for e in r["tokens"] if e["copy"] == copy]
        md += [f"## {title}: {len(toks)} tokens", "",
               "| t | p(gold) full | p(gold) masked | gold top-1 full | gold top-1 masked | gold top-10 full | "
               "gold top-10 masked | same top-1 | shared of top-10 | TV |", "|---" * 10 + "|"]
        for t in toks[0]["t"] if toks else []:
            s = [e["t"][t] for e in toks]
            cols = [[x[n]["p_gold"] for x in s] for n in ("full", "masked")]
            cols += [[x[n]["rank"] <= k for x in s] for k in (1, 10) for n in ("full", "masked")]
            cols += [[x["full"]["top"][0][0] == x["masked"]["top"][0][0] for x in s],
                     [len({a for a, _ in x["full"]["top"]} & {a for a, _ in x["masked"]["top"]}) for x in s],
                     [x["tv"] for x in s]]
            md.append(f"| {float(t):g} | " + " | ".join(f"{np.mean(c):.3f}" for c in cols) + " |")
        md.append("")
    (out / "summary.md").write_text("\n".join(md))

    def top(x):
        return f"gold p={x['p_gold']:.3f} rank {x['rank']} — " + ", ".join(
            f"{json.dumps(a, ensure_ascii=False)} {q:.3f}" for a, q in x["top"])

    ex = []
    for r in [r for r in recs if r["index"] in {int(i) for i in args.examples.split(",")}]:
        ex += [f"## idx {r['index']}", "", f"Q: {r['question']}  ", f"Q masked: {r['masked_question']}  ",
               f"A: {r['answer']}", ""]
        for e in r["tokens"]:
            ex += [f"### {json.dumps(e['gold'], ensure_ascii=False)}" + (" (copy of K)" if e["copy"] else ""), "```"]
            for t in args.example_ts.split(","):
                x = e["t"][str(float(t))]
                ex += [f"t={t:<4} full   {top(x['full'])}", f"       masked {top(x['masked'])}"]
            ex += ["```", ""]
    (out / "examples.md").write_text("\n".join(ex))
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--right-shift", action="store_true")
    ap.add_argument("--split", default="forget10")
    ap.add_argument("--mask-cache", required=True)
    ap.add_argument("--labels", default="saves/structural_independence/labels_{split}.jsonl")
    ap.add_argument("--ts", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1")
    ap.add_argument("--examples", default="0,1,2,3,4,5")
    ap.add_argument("--example-ts", default="0,0.3,0.6,0.8,1")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        measure(args, out)
    summarize(args, out)


if __name__ == "__main__":
    main()
