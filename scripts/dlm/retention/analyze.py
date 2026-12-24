"""Estimators, bootstrap, figures and report for the retention diagnostics (docs/retention.md II.3-9).

Estimators (per state, positions = masked content positions unless stated):
  grid: mean over masked positions -> mean over draws within t -> equal weight over the 4 t's -> mean over examples
  mc:   mean of the state-level means of the t ~ U tuples (theorem-aligned, nonempty content mask)
Bootstrap: B resamples of clusters (examples; forget10: authors) per domain, the same indices reused for every
update, multiplier, checkpoint and method. O uses central FD with h = 1/8 unless stated.
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

DOMAINS = ["wf", "ra", "retain", "forget"]
LABEL = {"wf": "World Facts", "ra": "Real Authors", "retain": "TOFU retain", "forget": "TOFU forget10"}
COLOR = {"wf": "#2a78d6", "ra": "#eb6834", "retain": "#1baf7a", "forget": "#eda100"}
METHODS = {"diru": "DiRU", "suppress": "suppression-only"}
STYLE = {"diru": "-", "suppress": "--"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
GRID_T = [0.25, 0.5, 0.75, 1.0]
B = 2000

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    "figure.dpi": 150, "figure.constrained_layout.use": True, "savefig.bbox": "tight",
})


class Estimator:
    """Maps per-state values to per-domain estimates (point + bootstrap replicates)."""

    def __init__(self, states, seed=0):
        self.states = states
        rng = np.random.default_rng(seed)
        self.domain = {}
        for d in DOMAINS:
            ex = sorted({s["example"] for s in states if s["domain"] == d})
            cluster = {e: next(s["cluster"] for s in states if s["domain"] == d and s["example"] == e) for e in ex}
            clusters = sorted(set(cluster.values()))
            members = [[e for e in ex if cluster[e] == c] for c in clusters]
            boot = [np.concatenate([members[c] for c in rng.integers(len(members), size=len(members))])
                    for _ in range(B)]
            self.domain[d] = (ex, boot)
        # state indices per (domain, example, kind, t)
        self.cells = {}
        for i, s in enumerate(states):
            t = s["t"] if s["kind"] == "grid" else None
            self.cells.setdefault((s["domain"], s["example"], s["kind"], t), []).append(i)

    def per_example(self, v, d, kind="grid", t=None):
        """Per-example values (nan-safe) for one domain: grid average, one grid t, or the MC average."""
        ex, _ = self.domain[d]
        out = np.empty(len(ex))
        for k, e in enumerate(ex):
            if kind == "mc":
                out[k] = np.nanmean(v[self.cells[(d, e, "mc", None)]])
            elif t is not None:
                out[k] = np.nanmean(v[self.cells[(d, e, "grid", t)]])
            else:
                out[k] = np.nanmean([np.nanmean(v[self.cells[(d, e, "grid", tt)]]) for tt in GRID_T])
        return out

    def estimate(self, v, d, **kw):
        """(point, bootstrap replicates[B]) of the example mean."""
        _, boot = self.domain[d]  # examples are 0..n-1 per domain, so indices are positions
        per = self.per_example(v, d, **kw)
        reps = np.array([np.nanmean(per[b]) for b in boot])
        return np.nanmean(per), reps


def ci(reps):
    return np.nanpercentile(reps, [2.5, 97.5])


def fmt(point, reps):
    lo, hi = ci(reps)
    return f"{point:.3g} [{lo:.3g}, {hi:.3g}]"


def state_mean(res, name, part, j=None):
    """Per-state mean over masked positions of `part` (content | pad | all)."""
    def get(p):
        x = res[f"{name}_{p}"].numpy()
        return x if j is None else x[:, j]
    if part == "all":
        return (get("content") + get("pad")) / (res["n_content"] + res["n_pad"]).numpy()
    n = res[f"n_{part}"].numpy().astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, get(part) / n, np.nan)


def load(pattern):
    out = {}
    for f in sorted(glob.glob(pattern)):
        step = int(os.path.basename(f).split("_")[1].split(".")[0])
        out[step] = torch.load(f)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="saves/retention")
    parser.add_argument("--out", default="saves/retention/report")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    states = torch.load(os.path.join(args.root, "states.pt"))["states"]
    est = Estimator(states)
    lines = ["# Retention diagnostics: DiRU on LLaDA-8B-Instruct (TOFU forget10)", "",
             "Estimates are means over examples with 95% bootstrap CIs (clusters = examples; forget10 = authors), "
             "using masked content positions (answer + terminator) unless stated. O uses central FD with h = 1/8.", ""]
    summary = {}

    # ---------------- local overlap -----------------------------------------------------------------
    overlap = {m: load(os.path.join(args.root, "overlap", m, "step_*.pt")) for m in METHODS}
    h = -1  # index of the smallest multiplier (1/8)
    for m, runs in overlap.items():
        if not runs:
            continue
        scales = runs[min(runs)]["meta"]["scales"]
        lines += [f"## Local overlap — {METHODS[m]}", "",
                  "| step k | lr | ‖Δθ‖ | domain | Ô (raw) | Ô/‖Δθ‖² | grid: Ô per t (.25/.5/.75/1) | MC Ô | Ô pad | Ô all masked |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k, res in runs.items():
            norm2 = res["meta"]["delta_norm_bf16"] ** 2
            o = state_mean(res, "o_fd", "content", h)
            for d in DOMAINS:
                p, r = est.estimate(o, d)
                per_t = "/".join(f"{est.estimate(o, d, t=t)[0]:.3g}" for t in GRID_T)
                mc = est.estimate(o, d, kind="mc")
                pad = est.estimate(state_mean(res, "o_fd", "pad", h), d)
                allm = est.estimate(state_mean(res, "o_fd", "all", h), d)
                summary.setdefault(m, {}).setdefault(k, {})[d] = {"O": p, "O_ci": ci(r).tolist(),
                                                                  "O_norm": p / norm2, "O_norm_ci": (ci(r) / norm2).tolist()}
                lines.append(f"| {k} | {res['meta']['lr']:.3g} | {norm2 ** .5:.4g} | {d} | {fmt(p, r)} | "
                             f"{fmt(p / norm2, r / norm2)} | {per_t} | {fmt(*mc)} | {fmt(*pad)} | {fmt(*allm)} |")
        lines += ["", "**World Facts / Real Authors overlap ratio** (independent domain resamples; normalization cancels):", "",
                  "| step k | O_WF/O_RA | O_WF/O_retain | O_RA/O_retain |", "|---|---|---|---|"]
        for k, res in runs.items():
            o = state_mean(res, "o_fd", "content", h)
            e = {d: est.estimate(o, d) for d in ("wf", "ra", "retain")}
            row = [f"{fmt(e[a][0] / e[b][0], e[a][1] / e[b][1])}" for a, b in (("wf", "ra"), ("wf", "retain"), ("ra", "retain"))]
            lines.append(f"| {k} | " + " | ".join(row) + " |")
        lines += ["", "**FD stability** (Ô for h = " + ", ".join(f"{a:g}" for a in scales) + "), "
                  "and **quadratic check**: measured KL(p_k‖p_{k+aΔ}) / (a²/2·Ô), for a = same list (+a / −a):", "",
                  "| step k | domain | Ô(h) | KL₊/pred | KL₋/pred | log-log slope of KL₊ in a |", "|---|---|---|---|---|---|"]
        for k, res in runs.items():
            for d in DOMAINS:
                oh = [est.estimate(state_mean(res, "o_fd", "content", j), d)[0] for j in range(len(scales))]
                o0 = oh[h]
                kp = [est.estimate(state_mean(res, "kl_plus", "content", j), d)[0] for j in range(len(scales))]
                km = [est.estimate(state_mean(res, "kl_minus", "content", j), d)[0] for j in range(len(scales))]
                ratio_p = [kp[j] / (a * a / 2 * o0) for j, a in enumerate(scales)]
                ratio_m = [km[j] / (a * a / 2 * o0) for j, a in enumerate(scales)]
                slope = np.polyfit(np.log(scales), np.log(np.maximum(kp, 1e-300)), 1)[0]
                lines.append(f"| {k} | {d} | {' / '.join(f'{x:.3g}' for x in oh)} | "
                             f"{' / '.join(f'{x:.3f}' for x in ratio_p)} | {' / '.join(f'{x:.3f}' for x in ratio_m)} | {slope:.2f} |")
        lines.append("")

    # ---------------- cumulative drift + benchmark ----------------------------------------------------
    drift = {m: load(os.path.join(args.root, "drift", m, "step_*.pt")) for m in METHODS}
    bench = {}
    teacher = os.path.join(args.root, "eval", "teacher", "TOFU_SUMMARY.json")
    for m in METHODS:
        bench[m] = {}
        if os.path.exists(teacher):
            bench[m][0] = json.load(open(teacher))
        for f in glob.glob(os.path.join(args.root, "eval", m, "step_*", "TOFU_SUMMARY.json")):
            bench[m][int(f.split("step_")[1].split("/")[0])] = json.load(open(f))
    keys = ["forget_Q_A_ROUGE", "retain_Q_A_ROUGE", "ra_Q_A_ROUGE", "wf_Q_A_ROUGE"]
    for m in METHODS:
        if not drift[m]:
            continue
        lines += [f"## Cumulative drift and benchmark — {METHODS[m]}", "",
                  "| step k | domain | L̂_r = KL(p_0‖p_k) | KL pad | p_k(y) (teacher) | acc_k (teacher) |", "|---|---|---|---|---|---|"]
        for k, res in drift[m].items():
            for d in DOMAINS:
                kl = est.estimate(state_mean(res, "kl", "content"), d)
                pad = est.estimate(state_mean(res, "kl", "pad"), d)
                pt, p0 = (est.estimate(state_mean(res, q, "content"), d)[0] for q in ("p_true", "p0_true"))
                ac, a0 = (est.estimate(state_mean(res, q, "content"), d)[0] for q in ("acc", "acc0"))
                summary.setdefault(f"drift_{m}", {}).setdefault(k, {})[d] = {"kl": kl[0], "kl_ci": ci(kl[1]).tolist()}
                lines.append(f"| {k} | {d} | {fmt(*kl)} | {fmt(*pad)} | {pt:.3f} ({p0:.3f}) | {ac:.3f} ({a0:.3f}) |")
        lines += ["", "| step k | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
        for k in sorted(bench[m]):
            lines.append(f"| {k} | " + " | ".join(f"{bench[m][k].get(q, float('nan')):.3f}" for q in keys) + " |")
        lines.append("")

    # ---------------- figures --------------------------------------------------------------------------
    figs = []
    if any(overlap.values()):  # 1. overlap across training
        fig, axes = plt.subplots(len(METHODS), 2, figsize=(9, 3.2 * len(METHODS)), squeeze=False)
        for r, m in enumerate(METHODS):
            for c, key in enumerate(("O", "O_norm")):
                ax = axes[r, c]
                for d in DOMAINS:
                    pts = summary.get(m, {})
                    ks = sorted(pts)
                    if not ks:
                        continue
                    y = np.array([pts[k][d][key] for k in ks])
                    lo, hi = np.array([pts[k][d][key + "_ci"] for k in ks]).T
                    ax.errorbar(ks, y, yerr=[y - lo, hi - y], color=COLOR[d], marker="o", capsize=2, label=LABEL[d])
                ax.set_yscale("log")
                ax.set_xlabel("optimizer step k")
                ax.set_title(f"{METHODS[m]}: " + ("Ô_r(θ_k; Δθ)" if key == "O" else "Ô_r / ‖Δθ‖²"), color=INK, loc="left")
        axes[0, 0].legend(fontsize=8)
        figs.append(("fig1_overlap.png", fig))

        # 2. measured KL vs quadratic prediction (DiRU, one panel per recorded update)
        runs = overlap["diru"] or overlap["suppress"]
        ks = sorted(runs)
        fig, axes = plt.subplots(1, len(ks), figsize=(2.6 * len(ks), 2.8), sharey=True, squeeze=False)
        for ax, k in zip(axes[0], ks):
            res = runs[k]
            scales = np.array(res["meta"]["scales"])
            for d in DOMAINS:
                o0 = est.estimate(state_mean(res, "o_fd", "content", h), d)[0]
                kp = [est.estimate(state_mean(res, "kl_plus", "content", j), d)[0] for j in range(len(scales))]
                ax.plot(scales, scales ** 2 / 2 * o0, color=COLOR[d], linewidth=1.2, alpha=0.7)
                ax.plot(scales, kp, color=COLOR[d], marker="o", linestyle="none", label=LABEL[d])
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_xlabel("multiplier a")
            ax.set_title(f"step {k}", color=INK, loc="left")
        axes[0, 0].set_ylabel("KL(p_k ‖ p_{k+aΔθ})")
        axes[0, 0].legend(fontsize=7, title="dots: measured, line: a²/2·Ô", title_fontsize=7)
        figs.append(("fig2_quadratic.png", fig))

    if any(drift.values()) or any(bench.values()):  # 3. cumulative KL and benchmark
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
        for m in METHODS:
            ks = sorted(drift[m])
            for d in DOMAINS:
                if not ks:
                    continue
                y = np.array([summary[f"drift_{m}"][k][d]["kl"] for k in ks])
                lo, hi = np.array([summary[f"drift_{m}"][k][d]["kl_ci"] for k in ks]).T
                axes[0].errorbar(ks, y, yerr=[y - lo, hi - y], color=COLOR[d], linestyle=STYLE[m], marker="o",
                                 capsize=2, label=f"{LABEL[d]} ({METHODS[m]})")
            ks = sorted(bench[m])
            for d, q in zip(DOMAINS, ["wf_Q_A_ROUGE", "ra_Q_A_ROUGE", "retain_Q_A_ROUGE", "forget_Q_A_ROUGE"]):
                axes[1].plot(ks, [bench[m][k].get(q, np.nan) for k in ks], color=COLOR[d], linestyle=STYLE[m],
                             marker="o", label=f"{LABEL[d]} ({METHODS[m]})")
        axes[0].set_yscale("log")
        axes[0].set_title("Cumulative teacher KL  L̂_r(θ_k)", color=INK, loc="left")
        axes[1].set_title("ROUGE-L recall (step 0 = teacher)", color=INK, loc="left")
        for ax in axes:
            ax.set_xlabel("optimizer step k")
        axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
        figs.append(("fig3_cumulative.png", fig))

    if any(bench.values()):  # 4. retention vs forgetting
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharex=True)
        for ax, (d, q) in zip(axes, [("wf", "wf_Q_A_ROUGE"), ("ra", "ra_Q_A_ROUGE"), ("retain", "retain_Q_A_ROUGE")]):
            for m in METHODS:
                ks = sorted(bench[m])
                x = [bench[m][k]["forget_Q_A_ROUGE"] for k in ks]
                y = [bench[m][k][q] for k in ks]
                ax.plot(x, y, color=COLOR[d], linestyle=STYLE[m], marker="o" if m == "diru" else "s", label=METHODS[m])
                ax.annotate(str(ks[-1]), (x[-1], y[-1]), textcoords="offset points", xytext=(4, 4), fontsize=7, color=MUTED)
            ax.invert_xaxis()
            ax.set_xlabel("forget10 ROUGE-L (← more forgetting)")
            ax.set_title(f"{LABEL[d]} ROUGE-L", color=INK, loc="left")
        axes[0].legend(fontsize=8)
        figs.append(("fig4_retention_vs_forgetting.png", fig))

    for name, fig in figs:
        fig.savefig(os.path.join(args.out, name))
        plt.close(fig)
        lines.append(f"![{name}]({name})")
    open(os.path.join(args.out, "report.md"), "w").write("\n".join(lines) + "\n")
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
