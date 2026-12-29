"""Assumption 1 (structural independence) in the theorem setting, on forget10 and retain_perturbed.

F_q = K, the training MC top-K% query words (sdu_cache); F_res = answer tokens inside a Haiku fact span
(llm_fact_labels.py). Template tau(x, y_t) = (M(x; K), M(y_t; copies of K ∪ F_res)). For every structural answer
token i (answer text, not a K copy, not in F_res) and t in TIMES, y_t ~ q_t over the response with i masked; scores
p(.|x, y_t) and p(.|tau(x, y_t)) at i. --shard k appends positions_k.csv per example (resumable); without --shard,
merges the parts into positions.csv and writes summary.md.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from sdu_behavior import QADataset, Shim, build_word_groups, get_model, table

SETS = {"forget": "forget10", "retain": "retain_perturbed"}
TIMES = [round(0.1 * k, 1) for k in range(1, 11)]


def token_roles(tok, ids, q, a, facts):
    """Per token of the unpadded chat: 'qs'/'qf' (query structural/fact), 'as'/'af' (answer), or None."""
    text = tok.decode(ids)
    if tok.is_fast:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        assert enc.input_ids == ids
        offsets = enc.offset_mapping
    else:
        ends = [len(tok.decode(ids[:k + 1])) for k in range(len(ids))]
        offsets = list(zip([0] + ends[:-1], ends))
    qs, as_ = text.find(q), text.rfind(a)
    fs = [(base + m.start(), base + m.end()) for s, base in ((q, qs), (a, as_)) for p in facts
          for m in re.finditer(re.escape(p), s)]
    roles = []
    for s, e in offsets:
        side = "q" if qs <= s and e <= qs + len(q) else "a" if as_ <= s and e <= as_ + len(a) else None
        roles.append(side and side + ("f" if any(s < fe and e > fb for fb, fe in fs) else "s"))
    return roles


@torch.no_grad()
def score(model, states, attn, pos, V, shift):
    logits = model(input_ids=states.cuda(), attention_mask=attn.cuda()).logits
    return F.log_softmax(logits[torch.arange(len(pos), device="cuda"), pos.cuda() - shift][:, :V].float(), -1)


def measure(args, out):
    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model, "torch_dtype": "bfloat16"}}))
    model.cuda().eval()
    shim, V, MASK = Shim(tok), len(tok), tok.mask_token_id
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    part = out / f"positions_{args.shard}.csv"
    done = {k for f in (out / "positions.csv", part) if f.exists()
            for k in map(tuple, pd.read_csv(f)[["set", "index"]].values)}

    for k_set, (name, split) in enumerate(SETS.items()):
        ds = QADataset({"path": "locuslab/TOFU", "name": split, "split": "train"}, tmpl, tok, max_length=256)
        labels = {r["index"]: r for r in map(json.loads, open(Path(args.labels) / f"labels_{split}.jsonl"))}
        cache = {int(i): v["query"] for i, v in json.load(open(args.cache.format(split=split)))["entries"].items()}
        for i in range(args.shard, len(ds), args.shards):
            if (name, i) in done:
                continue
            gen = torch.Generator().manual_seed(args.seed * 10**6 + k_set * 10**5 + i)
            lab, x = labels[i], ds[i]
            roles = token_roles(tok, x["input_ids"].tolist(), lab["question"], lab["answer"],
                                lab["question_facts"] + lab["answer_facts"])
            ids, lab_ids, attn = (v[0] for v in shim._extend_response_with_eos(
                x["input_ids"][None], x["labels"][None], x["input_ids"].ne(tok.pad_token_id)[None]))
            resp = lab_ids != -100
            words = build_word_groups(tok, ids, shim.query_mask(ids[None], resp[None], attn[None])[0].nonzero()[:, 0])
            kq = torch.zeros_like(resp)
            for w in cache[i]:
                kq[words[w]["positions"]] = True
            copy = shim.response_query_fact_mask(ids[None], resp[None], kq[None])[0].numpy()
            role = np.array(roles + [None] * (len(ids) - len(roles)), dtype=object)
            tau = kq.numpy() | copy | (role == "af")
            resp = resp.numpy()
            states, meta = [], []
            for t in TIMES:
                for j in np.flatnonzero((role == "as") & ~tau):
                    bg = (torch.rand(len(ids), generator=gen).numpy() < t) & resp
                    bg[j] = True
                    states += [torch.where(torch.from_numpy(m), MASK, ids) for m in (bg, bg | tau)]
                    meta.append(dict(set=name, index=i, t=t, pos=int(j), token=tok.decode([int(ids[j])]),
                                     n_k=int(kq.sum()), n_copy=int(copy.sum()), n_new=int((tau & resp & ~bg).sum())))
            rows = []
            for s in range(0, len(meta), args.bs):
                chunk = meta[s:s + args.bs]
                st = torch.stack(states[2 * s:2 * (s + len(chunk))])
                pos = torch.tensor([c["pos"] for c in chunk]).repeat_interleave(2)
                lp = score(model, st, attn.expand(len(st), -1), pos, V, int(args.right_shift)).view(len(chunk), 2, -1)
                g = lp.gather(-1, ids[pos[::2]].cuda()[:, None, None].expand(-1, 2, 1))[..., 0].cpu()
                d = lp[:, 1].exp() - lp[:, 0].exp()
                linf, tv = d.abs().max(-1).values.cpu(), 0.5 * d.abs().sum(-1).cpu()
                rows += [dict(c, lp_full=g[k, 0].item(), lp_tau=g[k, 1].item(), linf=linf[k].item(), tv=tv[k].item())
                         for k, c in enumerate(chunk)]
            pd.DataFrame(rows).to_csv(part, mode="a", header=not part.exists(), index=False)
            print(name, i, len(rows), flush=True)


def summarize(args, out):
    f, parts = out / "positions.csv", sorted(out.glob("positions_*.csv"))
    if parts:
        pd.concat(map(pd.read_csv, ([f] if f.exists() else []) + parts)).to_csv(f, index=False)
        for p in parts:
            p.unlink()
    df = pd.read_csv(f)
    df["p_full"], df["p_tau"] = np.exp(df.lp_full), np.exp(df.lp_tau)
    d = df.p_tau - df.p_full
    df["ad"], df["up"], df["dn"] = d.abs(), d.clip(lower=0), (-d).clip(lower=0)

    def agg(g):
        w = g.groupby("index")[["ad", "up"]].max()
        return pd.Series({
            "n": len(g), "p full": g.p_full.mean(), "p τ": g.p_tau.mean(), "mean rise": g.up.mean(),
            "mean drop": g.dn.mean(), "TV mean": g.tv.mean(),
            **{f"frac |Δ|≤{e}": (g.ad <= e).mean() for e in (0.01, 0.05, 0.1)},
            **{f"|Δ| p{int(q * 100)}": g.ad.quantile(q) for q in (0.5, 0.9, 0.95)}, "|Δ| max": g.ad.max(),
            "frac rise≤0.05": (g.up <= 0.05).mean(), "rise p99": g.up.quantile(0.99), "rise max": g.up.max(),
            "L∞ mean": g.linf.mean(), "L∞ p99": g.linf.quantile(0.99), "L∞ max": g.linf.max(),
            "ex worst |Δ| p50": w.ad.median(), "ex worst rise p50": w.up.median(),
            "ex worst rise p90": w.up.quantile(0.9)})

    by_t = df.groupby(["set", "t"]).apply(agg).reset_index().astype({"n": int})
    sections = {
        "Means": ["p full", "p τ", "mean rise", "mean drop", "TV mean"],
        "Two-sided: Δ = p(gold|τ) − p(gold|x,y_t) over structural tokens":
            ["frac |Δ|≤0.01", "frac |Δ|≤0.05", "frac |Δ|≤0.1", "|Δ| p50", "|Δ| p90", "|Δ| p95", "|Δ| max"],
        "One-sided: rise = max(0, Δ)": ["frac rise≤0.05", "rise p99", "rise max"],
        "L∞ = max_v |Δp(v)|": ["L∞ mean", "L∞ p99", "L∞ max"],
        "Worst position per example (median / p90 over examples)":
            ["ex worst |Δ| p50", "ex worst rise p50", "ex worst rise p90"]}
    top = df[df.t <= 0.3].nlargest(15, "up")[["set", "index", "t", "token", "p_full", "p_tau", "linf"]]
    top["token"] = top.token.map(repr)
    text = [f"# Structural independence (Assumption 1), theorem setting\n\nmodel: {args.model}\n",
            "τ masks K in the query and K copies + Haiku facts in the response; structural i = other answer-text "
            "tokens; y_t ~ q_t with i masked.\n"]
    for title, cols in sections.items():
        text += [f"## {title}", table(by_t[["set", "t", "n"] + cols]), ""]
    text = "\n".join(text + ["## Largest rises at t ≤ 0.3", table(top), ""])
    (out / "summary.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs")
    ap.add_argument("--labels", default="saves/structural_independence")
    ap.add_argument("--cache", default="saves/sdu_cache/llada_{split}_topk25.json")
    ap.add_argument("--right-shift", action="store_true")
    ap.add_argument("--bs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summarize(args, out) if args.shard is None else measure(args, out)


if __name__ == "__main__":
    main()
