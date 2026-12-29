"""SDU behavior on fact vs structural answer tokens (tokens.csv.gz).

forget10, retain_perturbed, real_authors_perturbed. Answer tokens are split lexically:
fact = content word absent from the question and not an answer-template word (answer df >= 10%),
structural = function/template words, punctuation, non-name question copies, subject = names copied from the
question. States t=1, t=0.5 (2 draws), leave-one-out; per masked token: log p(y0) and argmax accuracy under
each model, cosine of final-layer (post ln_f) hidden states theta vs theta0, and the theta0 attribution with
query names masked.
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


class Shim:
    _get_terminator_tensor = DiffusionFinetuneTrainer._get_terminator_tensor
    _extend_response_with_eos = DiffusionFinetuneTrainer._extend_response_with_eos
    query_mask = SU.query_mask
    name_mask = SU.query_fact_mask
    response_query_fact_mask = SU.response_query_fact_mask
    _QUERY_KEEP = SU._QUERY_KEEP

    def __init__(self, tok):
        self.processing_class, self.eos_pad_to, self.pad_id = tok, 128, tok.pad_token_id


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


def fmt(x):
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def summarize(tokdf, names):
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
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs")
    ap.add_argument("--models", nargs="+", required=True, help="name=path of unlearned models")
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
    shim = Shim(tok)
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
    summary = summarize(pd.read_csv(out / "tokens.csv.gz"), list(paths))
    (out / "summary.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
