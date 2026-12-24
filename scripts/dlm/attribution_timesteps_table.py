"""summary.md + s_vs_t.png from attribution_timesteps.py outputs (token-level means over forget positions)."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894"]
GROUPS = ["fact", "structural", "subject"]


def load(path):
    recs = [json.loads(line) for line in open(path)]
    ts = list(recs[0]["t"])
    group = np.array([g for r in recs for g in r["group"]])
    arr = {k: np.array([[x for r in recs for x in r["t"][t][k]] for t in ts]) for k in ("s", "p_cond", "p_cf", "n")}
    return recs, ts, group, arr


def mean(arr, key, sel):
    ok = (arr["n"] > 0) & sel
    return np.array([arr[key][i][ok[i]].mean() for i in range(len(ok))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="saves/attribution/timesteps")
    ap.add_argument("--models", nargs="+", default=["LLaDA-8B-Instruct_30ep", "LLaDA-1.5_30ep", "Dream-v0-Instruct-7B_30ep"])
    args = ap.parse_args()
    d = Path(args.dir)
    md, curves = [], {}
    for m in args.models:
        recs, ts, group, arr = load(d / f"{m}.jsonl")
        allsel = np.ones_like(group, dtype=bool)
        k = np.mean([r["masked_question"].count("[MASK]") for r in recs])
        counts = {g: int((group == g).sum()) for g in GROUPS}
        md += [f"## {m}", "", f"{len(recs)} examples, {len(group)} forget tokens ({counts}), mean |K| {k:.1f} words, "
               f"mean copies {np.mean([r['n_copy'] for r in recs]):.1f} tokens", "",
               "| t | s all | s fact | s structural | s subject | fact s>1 | fact p_cond | fact p_cf | structural p_cond | structural p_cf |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        cols = [mean(arr, "s", allsel)] + [mean(arr, "s", group == g) for g in GROUPS]
        cols.append(mean({"s": (arr["s"] > 1).astype(float), "n": arr["n"]}, "s", group == "fact"))
        cols += [mean(arr, key, group == g) for g in ("fact", "structural") for key in ("p_cond", "p_cf")]
        for i, t in enumerate(ts):
            md.append(f"| {float(t):g} | " + " | ".join(f"{c[i]:.3f}" for c in cols) + " |")
        md.append("")
        curves[m] = ([float(t) for t in ts], {g: mean(arr, "s", group == g) for g in ("fact", "structural")},
                     {key: mean(arr, key, group == "fact") for key in ("p_cond", "p_cf")})
    (d / "summary.md").write_text("\n".join(md))
    print("\n".join(md))

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    panels = [("s_t, fact tokens", lambda c: c[1]["fact"]), ("s_t, structural tokens", lambda c: c[1]["structural"]),
              ("p_cond(gold), fact tokens", lambda c: c[2]["p_cond"]), ("p_cf(gold), fact tokens", lambda c: c[2]["p_cf"])]
    for j, (ax, (title, get)) in enumerate(zip(axes, panels)):
        for color, (m, c) in zip(COLORS, curves.items()):
            ax.plot(c[0], get(c), color=color, lw=2, marker="o", ms=4, label=m.replace("_30ep", ""))
        ax.set_title(title, fontsize=11, loc="left")
        ax.set_xlabel("t (mask ratio)")
        ax.grid(color="#e6e6e6", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
        if j < 2:
            ax.set_ylim(0, max(max(c[1][g]) for c in curves.values() for g in c[1]) * 1.08)
        else:
            ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("mean s_t (nats)")
    axes[2].set_ylabel("mean probability")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("TOFU forget10, 30-epoch SFT models: attribution across t (K = MC top-50% query words)", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(d / "s_vs_t.png", dpi=150)


if __name__ == "__main__":
    main()
