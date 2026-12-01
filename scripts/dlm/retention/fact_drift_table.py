"""Markdown tables (example-bootstrap SE) from fact_drift.py outputs: python fact_drift_table.py runs/<datetime>"""
import glob
import os
import re
import sys

import numpy as np
import torch

run = sys.argv[1]
rng = np.random.default_rng(0)
files = {os.path.basename(f)[:-3]: f for f in glob.glob(f"{run}/*.pt")}
order = lambda n: (n != "teacher", n.split("_")[0] != "diru", n.split("_")[0], int(re.findall(r"\d+", n)[-1]) if n != "teacher" else 0)


def stats(d, dom):
    keep = np.array([x == dom for x in d["domain"]])
    ex = np.array(d["example"])[keep]
    n = d["n_content"].numpy()[keep]
    per = {k: d[k].numpy()[keep] / n for k in d if isinstance(d[k], torch.Tensor) and d[k].dtype == torch.float64 and k != "n_content"}
    per["f0_s0"], per["f0_c"] = 1 - per["m0_s0"], 1 - per["m0_c"]
    uniq = np.unique(ex)
    E = {k: np.array([v[ex == u].mean() for u in uniq]) for k, v in per.items()}  # example means
    fns = {
        "TV": lambda E, i: E["tv"][i].mean(),
        "eps_s0": lambda E, i: E["fact_s0"][i].mean() / E["f0_s0"][i].mean(),
        "eps_c": lambda E, i: E["fact_c"][i].mean() / E["f0_c"][i].mean(),
        "str_s0": lambda E, i: E["str_s0"][i].mean() / E["m0_s0"][i].mean(),
        "str_c": lambda E, i: E["str_c"][i].mean() / E["m0_c"][i].mean(),
        "dmass_s0": lambda E, i: E["dmass_s0"][i].mean(),
        "dp": lambda E, i: 100 * (E["p_true"][i] - E["p0_true"][i]).mean(),
        "dacc": lambda E, i: 100 * (E["acc"][i] - E["acc0"][i]).mean(),
    }
    allidx = np.arange(len(uniq))
    boots = [rng.integers(0, len(uniq), len(uniq)) for _ in range(1000)]
    return {k: (f(E, allidx), np.std([f(E, b) for b in boots])) for k, f in fns.items()}


names = sorted(files, key=order)
data = {n: torch.load(files[n], weights_only=False) for n in names}
for dom in ("wf", "ra", "forget"):
    print(f"\n## {dom}\n| ckpt | TV | eps (s=0) | eps (s<=log2) | str TV (s=0) | str TV (s<=log2) | |dm| (s=0) | dp gold (pp) | dacc (pp) |")
    print("|---|" + "---:|" * 8)
    for n in names:
        s = stats(data[n], dom)
        fmt = lambda k, p=3: f"{s[k][0]:.{p}f} ± {s[k][1]:.{p}f}"
        print(f"| {n} | {fmt('TV')} | {fmt('eps_s0')} | {fmt('eps_c')} | {fmt('str_s0')} | {fmt('str_c')} | {fmt('dmass_s0')} | "
              f"{fmt('dp', 1)} | {fmt('dacc', 1)} |")
d = data["teacher"]
nq = d["n_query"].numpy()
for dom in ("wf", "ra", "forget"):
    keep = np.array([x == dom for x in d["domain"]])
    print(dom, "frac states with empty query-entity mask:", float((nq[keep] == 0).mean()))
