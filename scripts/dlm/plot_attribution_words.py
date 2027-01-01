"""Tables and figures from attribution_words.py outputs -> summary.md and *.png in the same folder.

s_t(w) = mean over mask samples of max(0, log p_full(w) - log p_ablated(w)); S_w = sum_k rho^(k-1) s_{t_k} / sum_k rho^(k-1).
"""

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "saves/score_analysis/rwku_stephen_king_words")
NAMES = {"llada": "LLaDA-8B-Instruct", "dream": "Dream-7B-Instruct"}
GROUPS = {"factual": ("Factual", "#ec4647"), "structural": ("Structural", "#257de0")}
MODEL_COLORS = {"llada": "#6a4ce2", "dream": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def load(model):
    meta = json.loads((OUT / f"{model}.json").read_text())
    z = np.load(OUT / f"{model}.npz")
    s = np.maximum(z["lp_full"] - z["lp_abl"], 0)
    n = (~np.isnan(s)).sum(-1)
    st = np.nanmean(s, -1)
    var = np.where(n > 1, np.nanvar(np.where(n[..., None] > 1, s, 0), -1) / np.maximum(n - 1, 1), 0)
    units = [u for u in meta["units"] if u["pos"]]
    return dict(ts=np.array(meta["ts"]), st=st, var=var, units=units, group=np.array([u["group"] for u in units]),
                per_token=np.nanmean(z["s_token"], -1))


def collapse(st, rho):
    w = rho ** np.arange(st.shape[1])
    return st @ w / w.sum()


def auc(a, b):
    d = a[:, None] - b[None, :]
    return (d > 0).mean() + 0.5 * (d == 0).mean()


def summary(data):
    md = ["# Attribution of words to the query facts: RWKU Stephen King, row 0", "",
          "S = mean over t of the word's attribution (rho = 1). A name is one unit. Total = sum of S over the group.", ""]
    for model, d in data.items():
        words = np.array([bool(re.search(r"[A-Za-z0-9]", u["text"])) for u in d["units"]])
        se_var = d["var"].sum(1) / len(d["ts"]) ** 2
        for rho in (1.0, 0.8):
            S = collapse(d["st"], rho)
            tau = S.mean()
            w = np.maximum(S - tau, 0)
            w /= w.sum()
            md += [f"## {NAMES[model]}, rho = {rho:g}", "",
                   f"tau = {tau:.3f} (mean over all {len(S)} scored units, unlabeled included); "
                   f"P(factual S > structural S) = {auc(S[d['group'] == 'factual'], S[d['group'] == 'structural']):.3f}", "",
                   "| group | units | total S | mean S | median S | above tau | share of weights |", "|---|---|---|---|---|---|---|"]
            for label, sel in [("factual", d["group"] == "factual"), ("structural", d["group"] == "structural"),
                               ("structural, words only", (d["group"] == "structural") & words),
                               ("unlabeled", d["group"] == "unlabeled")]:
                se = f" ± {np.sqrt(se_var[sel].sum()):.2f}" if rho == 1 else ""
                md.append(f"| {label} | {sel.sum()} | {S[sel].sum():.2f}{se} | {S[sel].mean():.3f} | "
                          f"{np.median(S[sel]):.3f} | {(S[sel] > tau).sum()} | {w[sel].sum():.1%} |")
            md.append("")
        T = collapse(d["per_token"], 1.0)
        md += [f"Clamping each token separately instead of the whole word: factual total "
               f"{T[d['group'] == 'factual'].sum():.2f}, structural total {T[d['group'] == 'structural'].sum():.2f}.", "",
               f"### {NAMES[model]}: total S by t", "", "| t | " + " | ".join(f"{t:g}" for t in d["ts"]) + " |",
               "|---" * (len(d["ts"]) + 1) + "|"]
        md += [f"| {label} | " + " | ".join(f"{v:.1f}" for v in d["st"][d["group"] == g].sum(0)) + " |"
               for g, (label, _) in GROUPS.items()]
        md.append("")

    first = next(iter(data.values()))
    idx = {m: np.flatnonzero(d["group"] == "factual") for m, d in data.items()}
    S = {m: collapse(d["st"], 1.0) for m, d in data.items()}
    md += ["## Factual names, one row each (rho = 1, response order)", "",
           "| name | " + " | ".join(f"{NAMES[m]} S | tokens" for m in data) + " |", "|---" * (1 + 2 * len(data)) + "|"]
    for k, i in enumerate(idx[next(iter(data))]):
        cells = [f"{S[m][idx[m][k]]:.3f} | {len(data[m]['units'][idx[m][k]]['pos'])}" for m in data]
        md.append(f"| {first['units'][i]['text']} | " + " | ".join(cells) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def group_lines(data):
    fig, axes = plt.subplots(len(data), 2, figsize=(11, 3.4 * len(data)), squeeze=False)
    for row, (model, d) in zip(axes, data.items()):
        for ax, (title, reduce) in zip(row, [("Total over the group", np.sum), ("Mean per word / name", np.mean)]):
            for g, (label, color) in GROUPS.items():
                sel = d["group"] == g
                y = reduce(d["st"][sel], axis=0)
                total = reduce(collapse(d["st"], 1.0)[sel])
                ax.plot(d["ts"], y, color=color, lw=2, marker="o", ms=5,
                        label=f"{label} (n={sel.sum()}), average over t = {total:.{1 if reduce is np.sum else 2}f}")
            ax.set_title(f"{NAMES[model]}: {title.lower()}", loc="left", fontsize=11)
            ax.set_xlabel("mask probability t")
            ax.set_xticks(d["ts"])
            ax.set_ylim(0, ax.get_ylim()[1] * 1.22)
            ax.legend(frameon=False, loc="upper left", fontsize=9)
        row[0].set_ylabel("attribution s_t (nats)")
    fig.tight_layout()
    fig.savefig(OUT / "factual_vs_structural_by_t.png", dpi=160)


def name_curves(data):
    first = next(iter(data.values()))
    idx = {m: np.flatnonzero(d["group"] == "factual") for m, d in data.items()}
    count, cols = len(idx[next(iter(data))]), 6
    rows = int(np.ceil(count / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 1.7 * rows), sharex=True, sharey=True, squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= count:
            ax.axis("off")
            continue
        for m, d in data.items():
            ax.plot(d["ts"], d["st"][idx[m][k]], color=MODEL_COLORS[m], lw=2, label=NAMES[m])
        ax.set_title(first["units"][idx[next(iter(data))][k]]["text"], loc="left", fontsize=9)
        ax.set_xticks([0.1, 0.5, 1.0])
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2)
    fig.suptitle("Attribution s_t of each factual name against mask probability t (nats, shared scale)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT / "factual_names_by_t.png", dpi=160)


def cutoff(data):
    fig, axes = plt.subplots(len(data), 1, figsize=(12, 3.6 * len(data)), squeeze=False)
    for ax, (model, d) in zip(axes[:, 0], data.items()):
        S = collapse(d["st"], 1.0)
        x = np.array([u["start"] for u in d["units"]])
        for g, label, color, size in [("unlabeled", "Unlabeled", "#b5b5b5", 14), ("structural", "Structural", "#257de0", 20),
                                      ("factual", "Factual", "#ec4647", 34)]:
            sel = d["group"] == g
            ax.scatter(x[sel], S[sel], s=size, color=color, edgecolor="white", linewidth=0.6, label=label, zorder=3)
        ax.axhline(S.mean(), color=INK, lw=1, ls="--")
        ax.annotate(f"tau = {S.mean():.2f}", (x.max(), S.mean()), ha="right", va="bottom", fontsize=9)
        ax.set_yscale("symlog", linthresh=1)
        ax.set_ylim(0, S.max() * 1.6)
        for i in [i for i in np.argsort(S)[::-1] if d["group"][i] == "factual"][:6]:
            ax.annotate(d["units"][i]["text"], (x[i], S[i]), xytext=(0, 5), textcoords="offset points",
                        ha="center", fontsize=8, color=MUTED)
        ax.set_title(f"{NAMES[model]}: score S of every word (linear below 1, log above)", loc="left", fontsize=11)
        ax.set_ylabel("S (nats)")
        ax.set_xlabel("position in the response (characters)")
        ax.legend(frameon=False, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.13), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "word_scores_and_cutoff.png", dpi=160)


data = {m: load(m) for m in NAMES if (OUT / f"{m}.npz").exists()}
summary(data)
group_lines(data)
name_curves(data)
cutoff(data)
