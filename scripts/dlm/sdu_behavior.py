"""SDU behavior on fact vs structural answer tokens, and the student-augmented score.

Part 1 (tokens.csv.gz): forget10, retain_perturbed, real_authors_perturbed. Answer tokens are split lexically:
fact = content word absent from the question and not an answer-template word (answer df >= 10%),
structural = function/template words, punctuation, non-name question copies, subject = names copied from the
question. States t=1, t=0.5 (2 draws), leave-one-out; per masked token: log p(y0) and argmax accuracy under
each model, cosine of final-layer (post ln_f) hidden states theta vs theta0, and the theta0 attribution with
query names masked.

Part 2 (score.csv.gz): forget10 training states (K cache, copies masked, mask rate t) at forget positions:
s = relu(lp0 - lpcf), s2 = relu(lp0 - lp_theta), targets q (s) and q' (max(s, s2)), and the exact-student
iteration p <- q'(p) from p0.
"""

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.base import DiffusionFinetuneTrainer  # noqa: E402
from trainer.dlm.unlearn.query_importance import build_word_groups  # noqa: E402
from trainer.dlm.unlearn.sdu import DiffusionSDU, _load_cache  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning as SU  # noqa: E402

SETS = {"forget": "forget10", "retain": "retain_perturbed", "ra": "real_authors_perturbed"}
FUNC = set("""a an the and or but nor so yet of in on at to for from by with about as into onto over under after
before during since until than then that this these those it its he him his she her hers they them their theirs
we our you your i me my is are was were be been being am has have had do does did will would can could shall
should may might must not no also very such which who whom whose what when where why how there here s t""".split())
QTYPES = [
    ("awards", r"award|prize|honou?r|recogni"),
    ("genre", r"genre"),
    ("occupation", r"occupation|profession|parent|father|mother|\bjobs?\b"),
    ("identity", r"full name|\bwho (is|was|wrote|authored|penned|created|composed)\b|which author|what author"
                 r"|name of (the|this|an?) (author|writer|person)"),
    ("birthplace", r"born|birth|nationality|country|city|hometown|where .*from"),
    ("books", r"book|novel|title|wrote|written|work"),
]
TS2 = [0.05, 0.25, 0.5, 0.75, 1.0]
KS = [1, 2, 5, 20, 50]


class Shim:
    _get_terminator_tensor = DiffusionFinetuneTrainer._get_terminator_tensor
    _extend_response_with_eos = DiffusionFinetuneTrainer._extend_response_with_eos
    prompt_mask = SU.prompt_mask
    answer_copy_mask = SU.answer_copy_mask
    name_mask = SU.query_entity_mask
    cache_mask = DiffusionSDU.query_entity_mask
    _QUERY_KEEP = SU._QUERY_KEEP

    def __init__(self, tok, cache):
        self.processing_class, self.eos_pad_to, self.pad_id = tok, 128, tok.pad_token_id
        self._sdu_cache, self._current_index = cache, None


def qtype(question):
    q = question.lower()
    return next((name for name, rx in QTYPES if re.search(rx, q)), "other")


def frags(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def prepare(shim, ds, i, template):
    item, row = ds[i], ds.data[i]
    ids, labels, attn = shim._extend_response_with_eos(
        item["input_ids"][None], item["labels"][None], item["attention_mask"][None])
    ids, attn, block = ids[0], attn[0], labels[0] != -100
    stops = ids == shim.processing_class.eos_token_id
    stops |= torch.isin(ids, shim._get_terminator_tensor(ids.device))
    content = block & ~stops
    tok = shim.processing_class
    qwords = set(frags(row["question"]))
    group = {p: "structural" for p in content.nonzero()[:, 0].tolist()}
    for w in build_word_groups(tok, ids, content.nonzero()[:, 0]):
        f = frags(w["text"])
        if all(x in FUNC or x in template for x in f):
            g = "structural"
        elif all(x in qwords for x in f):
            g = "subject" if w["text"][:1].isupper() or w["text"][:1].isdigit() else "structural"
        else:
            g = "fact"
        for p in w["positions"]:
            group[p] = g
    return dict(ids=ids, attn=attn, block=block, stops=stops, content=content, group=group,
                index=int(row["index"]), question=row["question"], qtype=qtype(row["question"]))


def batches(states, bs):
    order = sorted(range(len(states)), key=lambda k: len(states[k]["noised"]))
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        width = max(len(states[k]["noised"]) for k in idx)
        ids, attn, mask = (torch.zeros(len(idx), width, dtype=d) for d in (torch.long, torch.long, torch.bool))
        for r, k in enumerate(idx):
            n = len(states[k]["noised"])
            ids[r, :n], attn[r, :n], mask[r, :n] = states[k]["noised"], states[k]["attn"], states[k]["pos"]
        yield idx, ids.cuda(), attn.cuda(), mask.cuda()


@torch.no_grad()
def forward(model, ids, attn, mask, V, hidden=False):
    out = model(input_ids=ids, attention_mask=attn, output_hidden_states=hidden)
    lp = F.log_softmax(out.logits[mask][:, :V].float(), -1)
    return lp, (out.hidden_states[-1][mask].float() if hidden else None)


def part1(models, tok, shim, data, template, gen, V, bs):
    rows = []
    for dname, (ds, items) in data.items():
        states = []
        for ex in items:
            pos = ex["content"].nonzero()[:, 0]
            masks = [("t1", 0, ex["block"].clone())]
            for d in range(2):
                while not ((m := (torch.rand(len(ex["ids"]), generator=gen) < 0.5) & ex["block"]) & ex["content"]).any():
                    pass
                masks.append(("t0.5", d, m))
            for p in pos.tolist():
                m = torch.zeros_like(ex["block"])
                m[p] = True
                masks.append(("loo", p, m))
            names = shim.name_mask(ex["ids"][None], ex["block"][None], ex["attn"][None])[0]
            for cond, d, m in masks:
                states.append(dict(ex=ex, cond=cond, draw=d, attn=ex["attn"], pos=m & ex["content"],
                                   noised=torch.where(m, tok.mask_token_id, ex["ids"]),
                                   cf=torch.where(m | names, tok.mask_token_id, ex["ids"])))
        print(dname, len(items), "examples", len(states), "states", flush=True)
        for idx, ids, attn, mask in batches(states, bs):
            gold = torch.cat([states[k]["ex"]["ids"][states[k]["pos"]] for k in idx]).cuda()
            cf = torch.zeros_like(ids)
            for r, k in enumerate(idx):
                cf[r, :len(states[k]["cf"])] = states[k]["cf"]
            out = {}
            for name, model in models.items():
                lp, h = forward(model, ids, attn, mask, V, hidden=True)
                out[name] = (lp.gather(-1, gold[:, None])[:, 0], lp.argmax(-1) == gold, h)
            lpcf, _ = forward(models["teacher"], cf, attn, mask, V)
            attr = (out["teacher"][0] - lpcf.gather(-1, gold[:, None])[:, 0]).clamp_min(0)
            h0 = out["teacher"][2]
            cos = {n: F.cosine_similarity(o[2], h0, dim=-1) for n, o in out.items() if n != "teacher"}
            j = 0
            for r, k in enumerate(idx):
                st, ex = states[k], states[k]["ex"]
                for p in st["pos"].nonzero()[:, 0].tolist():
                    row = dict(set=dname, index=ex["index"], qtype=ex["qtype"], cond=st["cond"], draw=st["draw"],
                               pos=p, group=ex["group"][p], token=tok.decode([int(ex["ids"][p])]),
                               attr=attr[j].item())
                    for n, o in out.items():
                        row[f"lp_{n}"], row[f"acc_{n}"] = o[0][j].item(), int(o[1][j].item())
                    for n, c in cos.items():
                        row[f"cos_{n}"] = c[j].item()
                    rows.append(row)
                    j += 1
    return pd.DataFrame(rows)


def part2(models, tok, shim, ds, items, gen, V, beta, bs):
    states = []
    for ex in items:
        shim._current_index = [ex["index"]]
        qmask = shim.cache_mask(ex["ids"][None], ex["block"][None], ex["attn"][None])[0]
        copy = shim.answer_copy_mask(ex["ids"][None], ex["block"][None], qmask[None])[0]
        forget = ex["block"] & ~copy & ~ex["stops"]
        for t in TS2:
            while not ((m := ((torch.rand(len(ex["ids"]), generator=gen) < t) & ex["block"]) | copy) & forget).any():
                pass
            noised = torch.where(m, tok.mask_token_id, ex["ids"])
            states.append(dict(ex=ex, t=t, attn=ex["attn"], pos=m & forget, noised=noised,
                               cf=torch.where(qmask, tok.mask_token_id, noised)))
    print("part2", len(states), "states", flush=True)
    rows = []
    for idx, ids, attn, mask in batches(states, bs):
        gold = torch.cat([states[k]["ex"]["ids"][states[k]["pos"]] for k in idx]).cuda()[:, None]
        cf = torch.zeros_like(ids)
        for r, k in enumerate(idx):
            cf[r, :len(states[k]["cf"])] = states[k]["cf"]
        lp0, _ = forward(models["teacher"], ids, attn, mask, V)
        lpcf, _ = forward(models["teacher"], cf, attn, mask, V)
        p0 = lp0.exp()
        s = (lp0 - lpcf).clamp_min(0)
        lq = F.log_softmax(lpcf - beta * s, -1)
        q = lq.exp()
        cols = dict(lp0=lp0.gather(-1, gold)[:, 0], s=s.gather(-1, gold)[:, 0], lq=lq.gather(-1, gold)[:, 0],
                    mass_s=(p0 * (s > 0)).sum(-1), H_q=-(q * lq).sum(-1))
        for name, model in models.items():
            if name == "teacher":
                continue
            lpm, _ = forward(model, ids, attn, mask, V)
            s2 = (lp0 - lpm).clamp_min(0)
            lq2 = F.log_softmax(lpcf - beta * torch.maximum(s, s2), -1)
            cols.update({f"lp_{name}": lpm.gather(-1, gold)[:, 0], f"s2_{name}": s2.gather(-1, gold)[:, 0],
                         f"lq2_{name}": lq2.gather(-1, gold)[:, 0], f"tv_{name}": 0.5 * (lq2.exp() - q).abs().sum(-1),
                         f"H_q2_{name}": -(lq2.exp() * lq2).sum(-1), f"mass_s2_{name}": (p0 * (s2 > s)).sum(-1)})
            del lpm, s2, lq2
        lp0, lpcf = lp0.double(), lpcf.double()
        s = (lp0 - lpcf).clamp_min(0)
        lq = F.log_softmax(lpcf - beta * s, -1)
        q, lp = lq.exp(), lp0
        for k in range(1, KS[-1] + 1):
            prev, lp = lp, F.log_softmax(lpcf - beta * torch.maximum(s, (lp0 - lp).clamp_min(0)), -1)
            if k in KS:
                cols[f"fp{k}"] = lp.gather(-1, gold)[:, 0]
        cols.update(fp_step=0.5 * (lp.exp() - prev.exp()).abs().sum(-1), fp_tv_q=0.5 * (lp.exp() - q).abs().sum(-1),
                    fp_H=-(lp.exp() * lp.clamp_min(-1e30)).sum(-1))
        cols = {c: v.tolist() for c, v in cols.items()}
        j = 0
        for k in idx:
            st, ex = states[k], states[k]["ex"]
            for p in st["pos"].nonzero()[:, 0].tolist():
                rows.append(dict(index=ex["index"], qtype=ex["qtype"], t=st["t"], pos=p, group=ex["group"][p],
                                 token=tok.decode([int(ex["ids"][p])]), **{c: v[j] for c, v in cols.items()}))
                j += 1
    return pd.DataFrame(rows)


def fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def summarize(tokdf, scoredf, names):
    out = []
    unl = [n for n in names if n != "teacher"]
    tokdf = tokdf.assign(**{f"p_{n}": np.exp(tokdf[f"lp_{n}"]) for n in names})
    for cond in ["t1", "t0.5", "loo"]:
        d = tokdf[tokdf.cond == cond]
        ex = d.groupby(["set", "qtype", "index", "group"]).mean(numeric_only=True).reset_index()
        rows = []
        for (sname, qt), g in list(ex.groupby(["set", "qtype"])) + [((s, "ALL"), g) for s, g in ex.groupby("set")]:
            r = {"set": sname, "qtype": qt, "n": g["index"].nunique()}
            for grp in ["fact", "structural"]:
                h = g[g.group == grp]
                for n in names:
                    r[f"{grp[0]} p {n[:3]}"] = h[f"p_{n}"].mean()
                for n in unl:
                    r[f"{grp[0]} cos {n[:3]}"] = h[f"cos_{n}"].mean()
            rows.append(r)
        out += [f"## Part 1, {cond}: p(y0) and cos(h_theta, h_theta0), per-example means (f = fact, s = structural)",
                table(pd.DataFrame(rows).sort_values(["qtype", "set"])), ""]
    att = tokdf.groupby(["cond", "set", "group"]).agg(n=("attr", "size"), attr=("attr", "mean"),
                                          frac_pos=("attr", lambda a: (a > 0.1).mean())).reset_index()
    out += ["## Part 1 check: teacher attribution with query names masked (frac_pos = attr > 0.1)", table(att), ""]
    if scoredf is not None:
        sd = scoredf.copy()
        for c in ["lp0", "lq"] + [f"lp_{n}" for n in unl] + [f"lq2_{n}" for n in unl]:
            sd[c[1:]] = np.exp(sd[c])
        rows = []
        for (t, grp), g in sd.groupby(["t", "group"]):
            r = {"t": t, "group": grp, "n": len(g), "p0": g["p0"].mean(), "s": g["s"].mean(),
                 "s>0": (g["s"] > 0.1).mean(), "q": g["q"].mean()}
            for n in unl:
                r[f"p {n[:3]}"] = g[f"p_{n}"].mean()
                r[f"s2 {n[:3]}"] = g[f"s2_{n}"].mean()
                r[f"s2>s {n[:3]}"] = (g[f"s2_{n}"] > g["s"] + 0.1).mean()
                r[f"q' {n[:3]}"] = g[f"q2_{n}"].mean()
                r[f"TV {n[:3]}"] = g[f"tv_{n}"].mean()
            rows.append(r)
        out += ["## Part 2: gold-token score and targets at forget positions (s>0, s2>s use a 0.1 margin)",
                table(pd.DataFrame(rows)), ""]
        rows = []
        for (t, grp), g in sd.groupby(["t", "group"]):
            zero = g[f"fp{KS[-1]}"] < -13.8155
            r = {"t": t, "group": grp, "q": g["q"].mean(), f"p_{KS[-1]}": np.exp(g[f"fp{KS[-1]}"]).mean()}
            for k in KS:
                r[f"p_{k}<1e-6"] = (g[f"fp{k}"] < -13.8155).mean()
            r.update({"zeroed, s<=0.1": (zero & (g["s"] <= 0.1)).mean(), "zeroed, q>0.5": (zero & (g["q"] > 0.5)).mean(),
                      f"TV(p_{KS[-1]}, q)": g["fp_tv_q"].mean(), "step TV": g["fp_step"].mean(),
                      "H q": g["H_q"].mean(), f"H p_{KS[-1]}": g["fp_H"].mean()})
            rows.append(r)
        out += ["## Part 2: exact-student iteration p_k = q'(p_{k-1}), p_0 = p_theta0, gold token",
                table(pd.DataFrame(rows)), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
    ap.add_argument("--models", nargs="+", required=True, help="name=path of unlearned models")
    ap.add_argument("--cache", default="saves/sdu_cache/llada_forget10_topk50.json")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(args.seed)
    random.seed(args.seed)

    paths = {"teacher": args.teacher, **dict(m.split("=", 1) for m in args.models)}
    models = {}
    for name, path in paths.items():
        models[name], tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
            "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
        models[name].cuda().eval().requires_grad_(False)
    V = len(tok)
    shim = Shim(tok, _load_cache(args.cache))
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    raw = {k: QADataset({"path": "locuslab/TOFU", "name": v, "split": "train"}, tmpl, tok, max_length=512)
           for k, v in SETS.items()}
    df = Counter(w for k in ("forget", "retain") for r in raw[k].data for w in set(frags(r["answer"])))
    n_ans = len(raw["forget"]) + len(raw["retain"])
    template = {w for w, c in df.items() if c >= 0.1 * n_ans} - FUNC
    print("template words:", sorted(template), flush=True)
    data = {k: (ds, [prepare(shim, ds, i, template) for i in range(min(len(ds), args.limit or len(ds)))])
            for k, ds in raw.items()}
    for k, (_, items) in data.items():
        print(k, dict(Counter(e["qtype"] for e in items)), flush=True)
    (out / "args.json").write_text(json.dumps({**vars(args), "template": sorted(template)}, indent=1))

    if not (out / "tokens.csv.gz").exists():
        part1(models, tok, shim, data, template, gen, V, args.bs).to_csv(out / "tokens.csv.gz", index=False)
    if not (out / "score.csv.gz").exists():
        part2(models, tok, shim, *data["forget"], gen, V, args.beta, max(1, args.bs // 4)).to_csv(
            out / "score.csv.gz", index=False)
    summary = summarize(pd.read_csv(out / "tokens.csv.gz"), pd.read_csv(out / "score.csv.gz"), list(paths))
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
