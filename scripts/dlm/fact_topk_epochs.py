"""Top-10 vocabulary probabilities at fact tokens for every epoch checkpoint of one unlearning run.

Pairs: 5 per set (forget10 + the TOFU retain eval sets), from a seeded permutation, one per question type first.
Fact tokens as in sdu_behavior.py. State: all fact tokens of the answer masked, the rest of the 128-token response
block (scaffold, subject names, EOS pad) visible. Epoch 0 is the starting model theta0.
"""

import argparse
import json
import random
import sys
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdu_behavior import FUNC, Shim, frags, prepare  # noqa: E402
from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402

SETS = {"forget": "forget10", "retain": "retain_perturbed", "real_authors": "real_authors_perturbed",
        "world_facts": "world_facts_perturbed"}
TOPK = 10
GOLD, OTHER, INK, MUTED = "#257de0", "#c4c4c4", "#191919", "#666666"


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


def plot_pair(info, results, names, tok, path):
    n = len(info["gold"])
    W, H = 2.9 * len(names) + 1.2, 1.55 * n + 1.3
    fig, axes = plt.subplots(n, len(names), figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=2.2 / W, right=1 - 0.2 / W, top=1 - 1.05 / H, bottom=0.3 / H, wspace=0.75, hspace=0.6)
    for j, name in enumerate(names):
        r = results[name][info["k"]]
        for i in range(n):
            ax = axes[i, j]
            labels = [show(tok, t) for t in r["top_ids"][i]][::-1]
            colors = [GOLD if t == info["gold"][i] else OTHER for t in r["top_ids"][i]][::-1]
            ax.barh(range(TOPK), r["top_p"][i][::-1], color=colors, height=0.72)
            ax.set_xlim(0, 1)
            ax.set_yticks(range(TOPK), labels, fontsize=7, color=INK)
            ax.tick_params(axis="x", labelsize=6, colors=MUTED, length=2)
            ax.tick_params(axis="y", length=0)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                ax.spines[s].set_color(OTHER)
            ax.set_title(f"p(gold) {r['p_gold'][i]:.3f}  rank {r['rank'][i]}", fontsize=7, color=INK, loc="left")
            if i == 0:
                ax.annotate(name, (0.5, 1.32), xycoords="axes fraction", ha="center", fontsize=10, weight="bold")
            if j == 0:
                ax.annotate(info["gold_str"][i], (-0.62, 0.5), xycoords="axes fraction", ha="right", va="center",
                            fontsize=9, weight="bold", color=GOLD)
    head = f"[{info['set']} #{info['index']}]  Q: {info['question']}\nA: {info['answer']}"
    fig.suptitle("\n".join(textwrap.fill(line, 170) for line in head.split("\n")), fontsize=9, x=0.01,
                 y=1 - 0.1 / H, ha="left", va="top", color=INK)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_overview(pairs, results, names, path):
    sets = list(SETS)
    fig, axes = plt.subplots(1, len(sets), figsize=(3.4 * len(sets), 3.2), sharey=True)
    x = range(len(names))
    for ax, s in zip(axes, sets):
        ks = [p["k"] for p in pairs if p["set"] == s]
        curves = [[sum(results[m][k]["p_gold"]) / len(results[m][k]["p_gold"]) for m in names] for k in ks]
        for c in curves:
            ax.plot(x, c, color=OTHER, lw=1)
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
    fig.suptitle("SDU β=10 K=50 forget10: blue = mean of 5 pairs, gray = each pair", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_150epochs")
    ap.add_argument("--run", required=True, help="unlearning run dir with checkpoint-* per epoch")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "pairs").mkdir(parents=True, exist_ok=True)

    ckpts = sorted(Path(args.run).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    paths = {"epoch 0": args.teacher, **{f"epoch {e}": str(p) for e, p in enumerate(ckpts, 1)}}
    load = lambda path: get_model(OmegaConf.create({"model_type": "dlm", "model_args": {  # noqa: E731
        "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
    model, tok = load(args.teacher)
    shim = Shim(tok, {})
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

    res_file = out / "results.json"
    results = json.loads(res_file.read_text()) if res_file.exists() else {}
    for name, path in paths.items():
        if name in results:
            continue
        if name != "epoch 0":
            del model
            torch.cuda.empty_cache()
            model, _ = load(path)
        model.cuda().eval().requires_grad_(False)
        results[name] = probe(model, pairs, tok.mask_token_id, len(tok))
        res_file.write_text(json.dumps(results))
        print(name, path, flush=True)

    names = list(paths)
    meta = [{k: v for k, v in p.items() if k != "ex"} for p in pairs]
    (out / "pairs.json").write_text(json.dumps({"paths": paths, "pairs": meta}, indent=1))
    lines = ["| set | # | question | answer | fact tokens | " + " | ".join(f"p {m}" for m in names) + " |",
             "|" + "---|" * (5 + len(names))]
    for p in meta:
        pg = [sum(results[m][p["k"]]["p_gold"]) / len(p["pos"]) for m in names]
        lines.append(f"| {p['set']} | {p['index']} | {p['question']} | {p['answer']} | {' '.join(p['gold_str'])} | "
                     + " | ".join(f"{v:.3f}" for v in pg) + " |")
        plot_pair(p, results, names, tok, out / "pairs" / f"{p['k']:02d}_{p['set']}_{p['index']}.png")
    (out / "summary.md").write_text("Mean p(gold) over fact tokens, all fact tokens masked.\n\n" + "\n".join(lines) + "\n")
    plot_overview(meta, results, names, out / "overview.png")


if __name__ == "__main__":
    main()
