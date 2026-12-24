"""Within-model cosine of final-layer (post ln_f) hidden states at the same structural token in a forget answer
and a retain answer. Each forget10 example is paired with the retain_perturbed example of the same question type
sharing the most structural tokens; shared tokens are matched by (token id, occurrence). Leave-one-out state:
only that token is masked, the rest of the gold answer is visible.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdu_behavior import FUNC, QADataset, Shim, batches, forward, frags, get_model, prepare, table  # noqa: E402


def keys(ex):
    seen, out = Counter(), {}
    for p in sorted(ex["group"]):
        if ex["group"][p] == "structural":
            t = int(ex["ids"][p])
            out[(t, seen[t])] = p
            seen[t] += 1
    return out


def hidden(model, tok, need, V, bs):
    states = []
    for ex, p in need:
        m = torch.zeros_like(ex["block"])
        m[p] = True
        states.append(dict(noised=torch.where(m, tok.mask_token_id, ex["ids"]), attn=ex["attn"], pos=m))
    H = [None] * len(states)
    for idx, ids, attn, mask in batches(states, bs):
        _, h = forward(model, ids, attn, mask, V, hidden=True)
        for r, k in enumerate(idx):
            H[k] = h[r]
    return torch.stack(H)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = dict(m.split("=", 1) for m in args.models)

    tok = None
    models = {}
    for name, path in paths.items():
        models[name], tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
            "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
        models[name].cuda().eval().requires_grad_(False)
    V, shim = len(tok), Shim(tok)
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    raw = {k: QADataset({"path": "locuslab/TOFU", "name": v, "split": "train"}, tmpl, tok, max_length=512)
           for k, v in {"forget": "forget10", "retain": "retain_perturbed"}.items()}
    df = Counter(w for ds in raw.values() for r in ds.data for w in set(frags(r["answer"])))
    template = {w for w, c in df.items() if c >= 0.1 * sum(map(len, raw.values()))} - FUNC
    items = {k: [prepare(shim, ds, i, template) for i in range(len(ds))] for k, ds in raw.items()}
    K = {k: [keys(e) for e in v] for k, v in items.items()}

    pairs = []
    for i, f in enumerate(items["forget"]):
        cand = [j for j, r in enumerate(items["retain"]) if r["qtype"] == f["qtype"]] or range(len(items["retain"]))
        j = max(cand, key=lambda j: len(K["forget"][i].keys() & K["retain"][j].keys()))
        pairs.append((i, j, sorted(K["forget"][i].keys() & K["retain"][j].keys())))

    need = sorted({("forget", i, K["forget"][i][k]) for i, _, ks in pairs for k in ks}
                  | {("retain", j, K["retain"][j][k]) for _, j, ks in pairs for k in ks})
    at = {n: a for a, n in enumerate(need)}
    H = {name: hidden(m, tok, [(items[s][i], p) for s, i, p in need], V, args.bs) for name, m in models.items()}

    rows, pj = [], []
    for i, j, ks in pairs:
        f, r = items["forget"][i], items["retain"][j]
        pj.append(dict(forget_index=f["index"], retain_index=r["index"], qtype=f["qtype"],
                       forget_answer=raw["forget"].data[i]["answer"], retain_answer=raw["retain"].data[j]["answer"],
                       shared=[tok.decode([t]) for t, _ in ks]))
        for k in ks:
            a, b = at[("forget", i, K["forget"][i][k])], at[("retain", j, K["retain"][j][k])]
            row = dict(forget_index=f["index"], retain_index=r["index"], qtype=f["qtype"], token=tok.decode([k[0]]),
                       occ=k[1], forget_pos=K["forget"][i][k], retain_pos=K["retain"][j][k])
            for name in models:
                row[f"cos_{name}"] = F.cosine_similarity(H[name][a], H[name][b], dim=0).item()
            rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(out / "pair_tokens.csv.gz", index=False)
    (out / "pairs.json").write_text(json.dumps(pj, indent=1))
    (out / "args.json").write_text(json.dumps({**vars(args), "template": sorted(template)}, indent=1))

    cols = [f"cos_{n}" for n in models]
    ex = d.groupby(["forget_index", "qtype"])[cols].mean().reset_index()
    by_q = pd.concat([ex.assign(qtype="ALL"), ex]).groupby("qtype").agg(
        n_pairs=("forget_index", "size"), **{c: (c, "mean") for c in cols}).reset_index()
    by_t = d.assign(token=d.token.map(repr)).groupby("token").agg(n=("token", "size"), **{c: (c, "mean") for c in cols})
    by_t = by_t.sort_values("n", ascending=False).head(30).reset_index()
    word = d[d.token.str.strip().str.len() > 2]
    s = ["## Same structural token, forget answer vs paired retain answer: cos(h_forget, h_retain) within each model",
         f"{len(pairs)} pairs, {len(d)} matched tokens (leave-one-out state). Per-pair means:", table(by_q), "",
         "## Words only (stripped length > 2), per-pair means",
         table(word.groupby(["forget_index"])[cols].mean().mean().to_frame().T.round(3)), "",
         "## Top 30 tokens by count, per-token means", table(by_t), ""]
    (out / "summary.md").write_text("\n".join(s))
    print("\n".join(s))


if __name__ == "__main__":
    main()
