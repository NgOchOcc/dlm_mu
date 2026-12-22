"""Entity independence of structural tokens: swap author A's name for author B's in query and answer, mask the same
aligned answer tokens (names stay visible), and compare the model's predictions at each masked position. Positions are
split by the trainer's attribution score s on the original (s = 0 structural, s > 0 factual).
Writes positions.csv and summary.md.
"""

import argparse
import collections
import difflib
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from structural_coverage import TIMES, Shim, _load_cache, get_model, DataCollatorForSupervisedDataset, QADataset
from sdu_behavior import table

SETS = {"forget": "forget10", "retain": "retain_perturbed"}
NAME = re.compile(r"[A-Z][\w'\-]*(?:\s+(?:[A-Z][\w'\-]*|al|bin|de|van|von|der|el|ibn|da|di))*\s+[A-Z][\w\-]*")


def author_names(ds, min_count=6):
    found = {}
    for i in range(len(ds)):
        q, a = ds.data[i]["question"], ds.data[i]["answer"]
        c = [m.group(0).replace("'s", "") for m in NAME.finditer(q)]
        c = [n for n in c if n in a]
        if c:
            found[i] = max(c, key=len)
    counts = collections.Counter(found.values())
    return {i: n for i, n in found.items() if counts[n] >= min_count}


@torch.no_grad()
def predict(model, ids, attn, pos, V):
    logits = model(input_ids=ids.cuda(), attention_mask=attn.cuda()).logits[pos.cuda()][:, :V]
    return F.log_softmax(logits.float(), -1)


def measure(args):
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    rng, gen = random.Random(args.seed), torch.Generator().manual_seed(args.seed)

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.model, "torch_dtype": "float32"}}))
    model.cuda().eval()
    shim = Shim(tok, model, 0.0, 0.0)
    V, MASK = shim.vocab_size, tok.mask_token_id
    term = shim._get_terminator_tensor(torch.device("cpu"))
    collate = DataCollatorForSupervisedDataset(tok, padding_side="right", index="index")
    tmpl = {"apply_chat_template": True, "system_prompt": None}

    rows = []
    for name, split in SETS.items():
        ds = QADataset({"path": "locuslab/TOFU", "name": split, "split": "train"}, tmpl, tok, max_length=512)
        shim._sdu_cache = _load_cache(f"saves/sdu_cache/llada_{split}_topk{args.k}.json")
        names = author_names(ds)
        authors = sorted(set(names.values()))
        pairs = [(i, a, rng.choice([b for b in authors if b != a])) for i, a in names.items()]
        print(name, len(pairs), "examples,", len(authors), "authors", flush=True)
        for t in TIMES:
            for start in range(0, len(pairs), args.bs):
                chunk = pairs[start:start + args.bs]
                swap = [ds._process_sample(ds.data[i]["question"].replace(a, b), ds.data[i]["answer"].replace(a, b), i)
                        for i, a, b in chunk]
                batch = [shim._extend_response_with_eos(*(x[k] for k in ("input_ids", "labels", "attention_mask")))
                         + (x["index"],) for x in (collate([ds[i] for i, _, _ in chunk]), collate(swap))]
                (ia, la, ma, index), (ib, lb, mb, _) = batch
                shim._current_index = index
                query = shim.query_entity_mask(ia, la != -100, ma)
                na, nb = ia.clone(), ib.clone()
                pa, pb = torch.zeros_like(ia, dtype=torch.bool), torch.zeros_like(ib, dtype=torch.bool)
                for r in range(len(chunk)):
                    qa, qb = ((l[r] != -100).nonzero()[:, 0] for l in (la, lb))
                    sm = difflib.SequenceMatcher(None, ia[r, qa].tolist(), ib[r, qb].tolist(), autojunk=False)
                    for blk in sm.get_matching_blocks():
                        for j in range(blk.size):
                            x, y = qa[blk.a + j], qb[blk.b + j]
                            if ia[r, x] == tok.eos_token_id or ia[r, x] in term:
                                continue
                            if torch.rand((), generator=gen) < t:
                                pa[r, x], pb[r, y] = True, True
                    na[r, pa[r]], nb[r, pb[r]] = MASK, MASK
                gold = ia[pa]
                assert torch.equal(gold, ib[pb])
                lpa, lpb = predict(model, na, ma, pa, V), predict(model, nb, mb, pb, V)
                lpq = predict(model, torch.where(query, MASK, na), ma, pa, V)
                s = (lpa.gather(-1, gold.cuda()[:, None]) - lpq.gather(-1, gold.cuda()[:, None]))[:, 0].clamp_min(0)
                tv = 0.5 * (lpa.exp() - lpb.exp()).abs().sum(-1)
                ga, gb = lpa.gather(-1, gold.cuda()[:, None])[:, 0], lpb.gather(-1, gold.cuda()[:, None])[:, 0]
                owner = pa.nonzero()[:, 0]
                for k in range(len(gold)):
                    i, a, b = chunk[int(owner[k])]
                    rows.append(dict(set=name, index=i, t=t, A=a, B=b, token=tok.decode([int(gold[k])]), s=s[k].item(),
                                     lp_A=ga[k].item(), lp_B=gb[k].item(), tv=tv[k].item()))
            print(name, t, "done", flush=True)

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "positions.csv"
    if not f.exists():
        measure(args).to_csv(f, index=False)
    df = pd.read_csv(f)
    df["class"] = (df.s > 0).map({False: "structural (s=0)", True: "factual (s>0)"})
    df["p_A"], df["p_B"] = np.exp(df.lp_A), np.exp(df.lp_B)
    df["abs_dlogp"], df["abs_dp"] = (df.lp_A - df.lp_B).abs(), (df.p_A - df.p_B).abs()

    def agg(g):
        return pd.Series({"n": len(g), "mean p_A": g.p_A.mean(), "mean p_B": g.p_B.mean(),
                          "median |dlogp|": g.abs_dlogp.median(), "mean |dp|": g.abs_dp.mean(),
                          "frac |dp|<0.05": (g.abs_dp < 0.05).mean(), "mean TV": g.tv.mean(),
                          "corr(p_A,p_B)": g.p_A.corr(g.p_B)})

    by_class = df.groupby(["set", "class"]).apply(agg).reset_index()
    by_t = df.groupby(["set", "class", "t"]).apply(agg).reset_index()[["set", "class", "t", "n", "mean |dp|", "mean TV"]]
    ex = df[df["class"] == "structural (s=0)"]
    ex = ex.sample(min(20, len(ex)), random_state=args.seed)
    ex = ex[["set", "A", "B", "token", "p_A", "p_B", "tv"]]
    text = "\n".join([f"# Entity independence of structural tokens\n\nmodel: {args.model}\nK={args.k}\n",
                      "## A vs B (name swapped in query and answer, same mask)", table(by_class), "",
                      "## By timestep", table(by_t), "", "## Random structural positions", table(ex), ""])
    (out / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
