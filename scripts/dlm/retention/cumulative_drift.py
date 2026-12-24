"""Original-teacher divergence L_r(theta_k) at saved checkpoints (docs/retention.md, II.7).

Per fixed state, over masked content and EOS-pad positions separately (sums + counts):
    kl       KL(p_0 || p_k)
    tv       TV(p_0, p_k)
    p_true   p_k(y_true)          (bounded score)       p0_true: same under the teacher
    acc      argmax p_k == y_true                         acc0:    same under the teacher
Both models are fp32 (TF32 off) on one GPU; log-softmax in fp64.
"""

import argparse
import os

import torch

from common import TEACHER, batches, fp32_exact, load_model, masked_logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    fp32_exact()
    data = torch.load(args.states)
    states, vocab = data["states"][:args.limit], data["vocab_size"]
    teacher, _ = load_model(TEACHER, "float32")
    model, _ = load_model(args.ckpt, "float32")

    n = len(states)
    names = ("kl", "tv", "p_true", "p0_true", "acc", "acc0")
    out = {f"{q}_{part}": torch.zeros(n, dtype=torch.float64) for q in names for part in ("content", "pad")}
    for idx, ids, attn, mask in batches(states, args.batch_size):
        z0s = masked_logits(teacher, ids, attn, mask, vocab)
        zks = masked_logits(model, ids, attn, mask, vocab)
        for i, z0, zk in zip(idx, z0s, zks):
            content = states[i]["content"].cuda()
            target = states[i]["target"].cuda()[:, None]
            lp0, lpk = z0.double().log_softmax(-1), zk.double().log_softmax(-1)
            values = {
                "kl": (lp0.exp() * (lp0 - lpk)).sum(-1),
                "tv": 0.5 * (lp0.exp() - lpk.exp()).abs().sum(-1),
                "p_true": lpk.gather(-1, target)[:, 0].exp(),
                "p0_true": lp0.gather(-1, target)[:, 0].exp(),
                "acc": (zk.argmax(-1, keepdim=True) == target)[:, 0].double(),
                "acc0": (z0.argmax(-1, keepdim=True) == target)[:, 0].double(),
            }
            for q, v in values.items():
                out[f"{q}_content"][i] = v[content].sum().item()
                out[f"{q}_pad"][i] = v[~content].sum().item()
    out["n_content"] = torch.tensor([int(st["content"].sum()) for st in states])
    out["n_pad"] = torch.tensor([int((~st["content"]).sum()) for st in states])
    torch.save({"ckpt": args.ckpt, **out}, args.out + ".tmp")
    os.replace(args.out + ".tmp", args.out)


if __name__ == "__main__":
    main()
