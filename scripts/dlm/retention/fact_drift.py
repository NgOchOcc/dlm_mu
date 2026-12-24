"""Factual vs structural drift on held-out inputs along unlearning trajectories (rebuttal Q1, eps_r).

Each masked content position is split with DiRU's own attribution rule, from the teacher theta_0 on the
state and on its query-entity-ablated copy M(x; K_H) (the trainer's counterfactual):
    s(v) = (log p0(v | x, y_t) - log p0(v | M(x;K), y_t))_+,    A = {s = 0} (paper V_s)   or   A = {s <= c}.
The structural component is the prediction renormalised on A, the factual one on V \\ A. Per position,
with m0 = p0(A), m = p(A), f0 = p0(V\\A) = 1 - m0:
    tv      TV(p, p0)                                      kl  KL(p0 || p)
    str     m0 * TV(p|A, p0|A)                             fact  f0 * TV(p|V\\A, p0|V\\A)
    dmass   |m - m0|            so tv <= str + fact + dmass;  eps_r estimate = E[fact] / E[1 - m0]
plus p_true / acc (and teacher p0_true / acc0) and goldstr = [gold in A]. Sums over content positions
per state; one file <out>/<name>.pt per checkpoint (skipped if present). fp32 weights, TF32 off,
fp64 log-softmax. The teacher container is reused: checkpoint weights are copied into it.
"""

import argparse
import glob
import math
import os
from types import SimpleNamespace

import torch

from common import TEACHER, batches, fp32_exact, load_model, masked_logits

BLOCK = 128  # response block = last 128 positions of every state (build_states.py)
SPLITS = {"s0": 0, "c": 1}  # A = {code <= k}; code 0: s = 0, 1: 0 < s <= c, 2: s > c


def load_weights(model, path):
    from safetensors.torch import load_file

    target, seen = model.state_dict(), set()
    for f in sorted(glob.glob(f"{path}/model*.safetensors")):
        for k, v in load_file(f).items():
            target[k].copy_(v)
            seen.add(k)
    assert seen == set(target), f"{path}: {len(seen)} of {len(target)} tensors"


def tv_cond(p, p0, A, m, m0):
    return 0.5 * (p * A / m.clamp_min(1e-300)[:, None] - p0 * A / m0.clamp_min(1e-300)[:, None]).abs().sum(-1)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--ckpts", nargs="+", required=True, help="name=path")
    parser.add_argument("--out", required=True)
    parser.add_argument("--domains", nargs="+", default=["wf", "ra", "forget"])
    parser.add_argument("--margin", type=float, default=math.log(2))
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning as DSU

    fp32_exact()
    os.makedirs(args.out, exist_ok=True)
    data = torch.load(args.states, weights_only=False)
    states, vocab = [s for s in data["states"] if s["domain"] in args.domains], data["vocab_size"]
    model, tok = load_model(TEACHER, "float32")
    shim = SimpleNamespace(processing_class=tok, pad_id=tok.pad_token_id, _QUERY_KEEP=DSU._QUERY_KEEP)
    shim.prompt_mask = lambda ids, answer, attn: DSU.prompt_mask(shim, ids, answer, attn)
    cf_states, n_query = [], []
    for s in states:
        block = torch.zeros_like(s["mask"])
        block[-BLOCK:] = True
        q = DSU.query_entity_mask(shim, s["ids"][None], block[None], s["attn"][None])[0]
        cf_states.append({**s, "noised": torch.where(q, tok.mask_token_id, s["noised"])})
        n_query.append(int(q.sum()))

    cache = [None] * len(states)  # (teacher log-probs fp32, attribution code uint8) at content positions
    for (idx, ids, attn, mask), (_, cf, _, _) in zip(batches(states, args.batch_size), batches(cf_states, args.batch_size)):
        for i, z, zc in zip(idx, masked_logits(model, ids, attn, mask, vocab), masked_logits(model, cf, attn, mask, vocab)):
            c = states[i]["content"].cuda()
            lp0, lpc = z[c].double().log_softmax(-1), zc[c].double().log_softmax(-1)
            s = (lp0 - lpc).clamp_min(0.0)
            cache[i] = (lp0.float(), (s > 0).to(torch.uint8) + (s > args.margin).to(torch.uint8))
    n_content = torch.tensor([int(s["content"].sum()) for s in states], dtype=torch.float64)
    meta = {"domain": [s["domain"] for s in states], "example": [s["example"] for s in states],
            "t": [s["t"] for s in states], "kind": [s["kind"] for s in states], "n_query": torch.tensor(n_query),
            "n_content": n_content, "margin": args.margin, "teacher": TEACHER}
    print(f"teacher cached: {len(states)} states, {int(n_content.sum())} content positions", flush=True)

    for spec in args.ckpts:
        name, path = spec.split("=", 1)
        out = f"{args.out}/{name}.pt"
        if os.path.exists(out):
            continue
        load_weights(model, path)
        sums = {}
        for idx, ids, attn, mask in batches(states, args.batch_size):
            for i, z in zip(idx, masked_logits(model, ids, attn, mask, vocab)):
                c = states[i]["content"].cuda()
                gold = states[i]["target"].cuda()[c][:, None]
                lp, lp0 = z[c].double().log_softmax(-1), cache[i][0].double()
                p, p0 = lp.exp(), lp0.exp()
                v = {"tv": 0.5 * (p - p0).abs().sum(-1), "kl": (p0 * (lp0 - lp)).sum(-1),
                     "p_true": p.gather(-1, gold)[:, 0], "p0_true": p0.gather(-1, gold)[:, 0],
                     "acc": (lp.argmax(-1) == gold[:, 0]).double(), "acc0": (lp0.argmax(-1) == gold[:, 0]).double()}
                for tag, k in SPLITS.items():
                    A = cache[i][1] <= k
                    m0, m = (p0 * A).sum(-1), (p * A).sum(-1)
                    f0, f = (p0 * ~A).sum(-1), (p * ~A).sum(-1)  # not 1 - m: rounding when m0 ~ 1
                    v[f"m0_{tag}"], v[f"dmass_{tag}"] = m0, (m - m0).abs()
                    v[f"str_{tag}"] = m0 * tv_cond(p, p0, A, m, m0)
                    v[f"fact_{tag}"] = f0 * tv_cond(p, p0, ~A, f, f0)
                    v[f"goldstr_{tag}"] = A.gather(-1, gold)[:, 0].double()
                for q, x in v.items():
                    sums.setdefault(q, torch.zeros(len(states), dtype=torch.float64))[i] = x.sum().item()
        torch.save({"ckpt": path, **meta, **sums}, out + ".tmp")
        os.replace(out + ".tmp", out)
        for dom in args.domains:
            keep = torch.tensor([d == dom for d in meta["domain"]])
            mu = lambda q: float((sums[q][keep] / n_content[keep]).mean())
            print(f"{name:<12} {dom:<6} tv={mu('tv'):.4f} " + " ".join(
                f"[{t}] eps={mu(f'fact_{t}') / (1 - mu(f'm0_{t}')):.4f} str={mu(f'str_{t}') / mu(f'm0_{t}'):.4f} "
                f"dmass={mu(f'dmass_{t}'):.4f} m0={mu(f'm0_{t}'):.3f}" for t in SPLITS)
                + f" dp={100 * (mu('p_true') - mu('p0_true')):+.2f} dacc={100 * (mu('acc') - mu('acc0')):+.2f}", flush=True)


if __name__ == "__main__":
    main()
