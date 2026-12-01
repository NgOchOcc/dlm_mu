"""Overlap O_r(theta_k; dtheta) and local KL for recorded updates (docs/retention.md, II.4-6).

For each update dir (theta_k in model.safetensors, dtheta in delta.safetensors) and every fixed
state, at each multiplier a in SCALES:

    kl_plus[a]  = mean_i KL(p_k || p_{k + a dtheta})       kl_minus[a]: same with -a
    o_fd[a]     = mean_i sum_v p_k(v) ((log p_{k+a} - log p_{k-a}) / 2a)^2   (central FD, h = a)

Means are over masked content positions and, separately, masked EOS-pad positions (stored as
sums and counts). Weights are fp32 with TF32 off; theta_k + a dtheta is formed per tensor from
the saved bf16 theta_k and bf16 dtheta, so perturbations are not rounded away; log-softmax and
reductions run in fp64.
"""

import argparse
import json
import os

import torch
from safetensors.torch import load_file

from common import batches, fp32_exact, load_model, masked_logits

SCALES = [1.0, 0.5, 0.25, 0.125]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--update", required=True, help="step dir with model/delta safetensors")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=64, help="states held per base-logit chunk")
    parser.add_argument("--limit", type=int, default=None, help="first N states only (smoke test)")
    args = parser.parse_args()

    fp32_exact()
    data = torch.load(args.states)
    states, vocab = data["states"][:args.limit], data["vocab_size"]
    model, _ = load_model(args.update, "float32")
    params = dict(model.named_parameters())
    base = {n: p.detach().to(torch.bfloat16) for n, p in params.items()}
    delta = load_file(os.path.join(args.update, "delta.safetensors"), device="cuda")
    assert delta.keys() == params.keys(), set(delta) ^ set(params)

    @torch.no_grad()
    def set_scale(a):
        for n, p in params.items():
            p.copy_(base[n].float().add_(delta[n].float(), alpha=a))

    n, s = len(states), len(SCALES)
    out = {f"{q}_{part}": torch.zeros(n, s, dtype=torch.float64)
           for q in ("kl_plus", "kl_minus", "o_fd") for part in ("content", "pad")}
    out["n_content"] = torch.tensor([int(st["content"].sum()) for st in states])
    out["n_pad"] = torch.tensor([int((~st["content"]).sum()) for st in states])

    def logits(chunk_states):
        """Raw fp32 logits at masked positions; log-softmax is taken in fp64 where used."""
        result = {}
        for idx, ids, attn, mask in batches(chunk_states, args.batch_size):
            result.update(zip(idx, masked_logits(model, ids, attn, mask, vocab)))
        return result

    def put(name, j, i, values, content):
        out[f"{name}_content"][i, j] = values[content].sum().item()
        out[f"{name}_pad"][i, j] = values[~content].sum().item()

    for start in range(0, n, args.chunk):
        chunk = states[start:start + args.chunk]
        set_scale(0.0)
        base_z = logits(chunk)
        for j, a in enumerate(SCALES):
            set_scale(a)
            plus_z = logits(chunk)
            set_scale(-a)
            for idx, ids, attn, mask in batches(chunk, args.batch_size):
                for i, zm in zip(idx, masked_logits(model, ids, attn, mask, vocab)):
                    content = chunk[i]["content"].cuda()
                    lp0 = base_z[i].double().log_softmax(-1)
                    lpp = plus_z[i].double().log_softmax(-1)
                    lpm = zm.double().log_softmax(-1)
                    p0 = lp0.exp()
                    put("kl_plus", j, start + i, (p0 * (lp0 - lpp)).sum(-1), content)
                    put("kl_minus", j, start + i, (p0 * (lp0 - lpm)).sum(-1), content)
                    put("o_fd", j, start + i, (p0 * ((lpp - lpm) / (2 * a)).pow(2)).sum(-1), content)
            del plus_z
        del base_z
        print(f"{args.update}: {min(start + args.chunk, n)}/{n} states", flush=True)

    meta = json.load(open(os.path.join(args.update, "meta.json")))
    meta.update(scales=SCALES, states=args.states, n_states=n)
    torch.save({"meta": meta, **out}, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
