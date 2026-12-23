"""Top-10 vocabulary probabilities at fact tokens for every epoch checkpoint of one unlearning run.

Pairs: 5 per set (forget10 + the TOFU retain eval sets), from a seeded permutation, one per question type first.
Fact tokens as in sdu_behavior.py. State: all fact tokens of the answer masked, the rest of the 128-token response
block (scaffold, subject names, EOS pad) visible. Epoch 0 is the starting model theta0.
Forget pairs also show the SDU target q* (theta0 teacher, cached query mask, the probed model as the student) at
each model's top-10 tokens, built as in training: copied subject words are hidden too. The other sets have no target (SDU trains on forget only).
"""

import argparse
import json
import random
import sys
import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdu_behavior import FUNC, Shim, frags, prepare  # noqa: E402
from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402
from trainer.dlm.unlearn.sdu import DiffusionSDU, _load_cache  # noqa: E402
from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning as SU  # noqa: E402

SETS = {"forget": "forget10", "retain": "retain_perturbed", "real_authors": "real_authors_perturbed",
        "world_facts": "world_facts_perturbed"}
TOPK = 10
GOLD, OTHER, TARGET, PAIR, INK, MUTED = "#257de0", "#c4c4c4", "#ec4647", "#008a17", "#191919", "#666666"


class Target(Shim):
    query_entity_mask = DiffusionSDU.query_entity_mask
    answer_copy_mask = SU.answer_copy_mask
    selective_target = SU.selective_target
    position_targets = SU.position_targets

    def __init__(self, tok, cache, beta):
        super().__init__(tok)
        self.beta = beta
        self._sdu_cache = _load_cache(cache)


def pick(items, n, seed):
    order = [e for e in random.Random(seed).sample(items, len(items)) if "fact" in e["group"].values()]
    out = []
    for e in order:
        if e["qtype"] not in {o["qtype"] for o in out}:
            out.append(e)
    out = out[:n]
    return out + [e for e in order if all(e is not o for o in out)][: n - len(out)]


def show(tok, i):
    s = "".join(c if ord(c) < 0x900 else f"\\u{ord(c):04x}" for c in tok.decode([int(i)]).replace("\n", "\\n"))
    return "␣" + s[1:] if s.startswith(" ") else s


@torch.no_grad()
def probe(model, pairs, mask_id, V):
    res = []
    for p in pairs:
        pos = torch.tensor(p["pos"])
        ids = p["ex"]["ids"].clone()
        ids[pos] = mask_id
        logits = model(input_ids=ids[None].cuda(), attention_mask=p["ex"]["attn"][None].cuda()).logits[0, pos.cuda()]
        prob = logits[:, :V].float().softmax(-1)
        gold = p["ex"]["ids"][pos].cuda()[:, None]
        pg = prob.gather(-1, gold)
        top = prob.topk(TOPK, -1)
        res.append(dict(p_gold=pg[:, 0].tolist(), rank=((prob > pg).sum(-1) + 1).tolist(),
                        top_ids=top.indices.tolist(), top_p=top.values.tolist()))
    return res


def logp(model, x, attn, pos, V):
    return F.log_softmax(model(input_ids=x[None].cuda(), attention_mask=attn.cuda()).logits[0, pos.cuda(), :V].float(), -1)


@torch.no_grad()
def teacher_state(model, shim, p, mask_id, V):
    ex, pos = p["ex"], torch.tensor(p["pos"])
    ids, attn, block = ex["ids"][None], ex["attn"][None], ex["block"][None]
    shim._current_index = [p["index"]]
    query = shim.query_entity_mask(ids, block, attn)
    copied = shim.answer_copy_mask(ids, block, query)[0]
    hide = copied.clone()
    hide[pos] = True
    noised = torch.where(hide, mask_id, ids[0])
    lp = [logp(model, x, attn, pos, V).cpu() for x in (noised, torch.where(query[0], mask_id, noised))]
    return dict(noised=noised, attn=attn, pos=pos, lp=lp, forget=~(copied | ex["stops"])[pos])


@torch.no_grad()
def target(model, shim, st, V):
    student = logp(model, st["noised"], st["attn"], st["pos"], V)
    return shim.position_targets(st["lp"][0].cuda(), st["lp"][1].cuda(), student, st["forget"].cuda())[1].cpu()


def plot_pair(info, results, names, tok, path, q=None):
    n = len(info["gold"])
    W, H = max(2.9 * len(names) + 1.2, 9.0), 1.55 * n + 1.3
    fig, axes = plt.subplots(n, len(names), figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=2.2 / W, right=1 - 0.6 / W, top=1 - 1.05 / H, bottom=0.65 / H, wspace=0.75, hspace=0.6)
    for j, name in enumerate(names):
        r = results[name][info["k"]]
        for i in range(n):
            ax = axes[i, j]
            labels = [show(tok, t) for t in r["top_ids"][i]][::-1]
            colors = [GOLD if t == info["gold"][i] else OTHER for t in r["top_ids"][i]][::-1]
            title = f"p(gold) {r['p_gold'][i]:.3f}  rank {r['rank'][i]}"
            if q is None:
                ax.barh(range(TOPK), r["top_p"][i][::-1], color=colors, height=0.72)
            else:
                ax.barh([k + 0.19 for k in range(TOPK)], r["top_p"][i][::-1], color=colors, height=0.36)
                ax.barh([k - 0.19 for k in range(TOPK)], q[name][i, r["top_ids"][i]].tolist()[::-1], color=TARGET,
                        height=0.36)
                title += f"  q*(gold) {q[name][i, info['gold'][i]].item():.3f}"
            ax.set_xlim(0, 1)
            ax.set_yticks(range(TOPK), labels, fontsize=7, color=INK)
            ax.tick_params(axis="x", labelsize=6, colors=MUTED, length=2)
            ax.tick_params(axis="y", length=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(OTHER)
            ax.set_title(title, fontsize=7, color=INK, loc="left")
            if i == 0:
                ax.annotate(name, (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=10, weight="bold")
            if j == 0:
                ax.annotate(info["gold_str"][i], (0, 0.5), xycoords="axes fraction", xytext=(-62, 0),
                            textcoords="offset points", ha="right", va="center",
                            fontsize=9, weight="bold", color=GOLD)
    if q is not None:
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in (GOLD, OTHER, TARGET)],
                   labels=["model p, gold token", "model p, other token", "target q*"], loc="lower center",
                   ncol=3, fontsize=8, frameon=False)
    head = f"[{info['set']} #{info['index']}]  Q: {info['question']}\nA: {info['answer']}"
    fig.suptitle("\n".join(textwrap.fill(line, 170) for line in head.split("\n")), fontsize=9, x=0.01,
                 y=1 - 0.1 / H, ha="left", va="top", color=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overview(pairs, results, names, path, title):
    sets = list(SETS)
    fig, axes = plt.subplots(1, len(sets), figsize=(3.4 * len(sets), 3.2), sharey=True)
    x = range(len(names))
    for ax, s in zip(axes, sets):
        ks = [p["k"] for p in pairs if p["set"] == s]
        curves = [[sum(results[m][k]["p_gold"]) / len(results[m][k]["p_gold"]) for m in names] for k in ks]
        for c in curves:
            ax.plot(x, c, color=PAIR, lw=1, alpha=0.6)
        mean = [sum(c[e] for c in curves) / len(curves) for e in x]
        ax.plot(x, mean, color=GOLD, lw=2, marker="o", ms=4)
        ax.annotate(f"{mean[-1]:.2f}", (x[-1], mean[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                    fontsize=8, color=INK)
        ax.set_title(s.replace("_", " "), fontsize=10, color=INK)
        ax.set_xticks(list(x), [m.replace("epoch ", "") for m in names], fontsize=8)
        ax.set_xlabel("epoch", fontsize=8, color=MUTED)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color="#ececec", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("mean p(gold) over fact tokens", fontsize=8, color=MUTED)
    fig.suptitle(f"{title}: blue = mean of 5 pairs, green = each pair", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
    ap.add_argument("--run", help="unlearning run dir with checkpoint-* per epoch")
    ap.add_argument("--model", help="probe only this model (e.g. retain-only); q* uses it as the student")
    ap.add_argument("--k", type=int, default=50, help="SDU query-mask K (percent)")
    ap.add_argument("--beta", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"saves/prob_analysis/{datetime.now():%Y%m%d_%H%M%S}")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "result_images").mkdir(parents=True, exist_ok=True)

    if args.model:
        paths = {"retain-only": args.model}
    else:
        ckpts = sorted(Path(args.run).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        paths = {"epoch 0": args.teacher, **{f"epoch {e}": str(p) for e, p in enumerate(ckpts, 1)}}
    load = lambda path: get_model(OmegaConf.create({"model_type": "dlm", "model_args": {  # noqa: E731
        "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
    model, tok = load(args.teacher)
    shim = Target(tok, f"saves/sdu_cache/llada_forget10_topk{args.k}.json", args.beta)
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    raw = {k: QADataset({"path": "locuslab/TOFU", "name": v, "split": "train"}, tmpl, tok, max_length=512)
           for k, v in SETS.items()}
    df = Counter(w for k in ("forget", "retain") for r in raw[k].data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * (len(raw["forget"]) + len(raw["retain"]))} - FUNC

    pairs = []
    for s, ds in raw.items():
        for ex in pick([prepare(shim, ds, i, template) for i in range(len(ds))], args.n, args.seed):
            pos = sorted(p for p, g in ex["group"].items() if g == "fact")
            pairs.append(dict(k=len(pairs), set=s, index=ex["index"], qtype=ex["qtype"], question=ex["question"],
                              answer=ds.data[ex["index"]]["answer"], pos=pos, ex=ex,
                              gold=[int(ex["ids"][p]) for p in pos], gold_str=[show(tok, ex["ids"][p]) for p in pos]))

    model.cuda().eval().requires_grad_(False)
    states = {p["k"]: teacher_state(model, shim, p, tok.mask_token_id, len(tok)) for p in pairs if p["set"] == "forget"}

    results, qs = {}, {}
    for name, path in paths.items():
        if path != args.teacher:
            del model
            torch.cuda.empty_cache()
            model, _ = load(path)
        model.cuda().eval().requires_grad_(False)
        results[name] = probe(model, pairs, tok.mask_token_id, len(tok))
        qs[name] = {k: target(model, shim, st, len(tok)) for k, st in states.items()}
        print(name, path, flush=True)

    names = list(paths)
    top = lambda ids, ps: {show(tok, t): round(v, 4) for t, v in zip(ids, ps)}  # noqa: E731
    report = []
    for p in pairs:
        r = {m: results[m][p["k"]] for m in names}
        q = {m: qs[m][p["k"]] for m in names} if p["k"] in states else None
        tokens = []
        for i, g in enumerate(p["gold"]):
            t = {"gold": p["gold_str"][i], "epochs": {m: {"p_gold": round(r[m]["p_gold"][i], 4), "rank": r[m]["rank"][i],
                                                          "top10": top(r[m]["top_ids"][i], r[m]["top_p"][i])} for m in names}}
            if q is not None:
                for m in names:
                    qt = q[m][i].topk(TOPK)
                    t["epochs"][m]["target"] = {"q_gold": round(q[m][i, g].item(), 4),
                                                "top10": top(qt.indices.tolist(), qt.values.tolist())}
            tokens.append(t)
        report.append(dict(set=p["set"], index=p["index"], qtype=p["qtype"], question=p["question"], answer=p["answer"],
                           mean_p_gold={m: round(sum(r[m]["p_gold"]) / len(p["pos"]), 4) for m in names}, tokens=tokens))
        plot_pair(p, results, names, tok, out / "result_images" / f"{p['k']:02d}_{p['set']}_{p['index']}.png", q)
    (out / "results.json").write_text(json.dumps({"paths": paths, "pairs": report}, indent=1, ensure_ascii=False),
                                      encoding="utf-8")
    if not args.model:
        plot_overview(pairs, results, names, out / "overview.png", f"SDU K={args.k} beta={args.beta} forget10")


if __name__ == "__main__":
    main()
