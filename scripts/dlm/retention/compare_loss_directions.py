"""Matched initial-gradient controls, not a training or generation benchmark.

All objectives use the same forget examples, ordinary response corruptions and
all-masked-position reduction. Probe derivatives also report first-order
forgetting normalization; this is not a finite-step matched-forgetting run.
"""

import argparse
import json
import os
import random
import time
from types import SimpleNamespace

import numpy as np
import torch

from common import TEACHER, batches, fp32_exact, load_model, masked_logits
from check_paper_loss import log_probs, paper_kl

METHODS = ["diru", "counterfactual", "suppression", "gradient_ascent", "target_to_student"]
DOMAINS = ["wf", "ra", "retain", "forget"]
WIDTHS = [0.125, 0.0625]
ALPHAS = [-0.125, -0.0625, 0.0, 0.0625, 0.125, 1.0]


def objective(method, lp, lp0, lpcf, gold, beta):
    n = max(1, len(lp))
    score = (lp0 - lpcf).clamp_min(0)
    if method == "counterfactual":
        return paper_kl(lp, lpcf)
    if method == "suppression":
        return beta * (lp.exp() * score).sum() / n
    if method == "gradient_ascent":
        return lp.gather(-1, gold[:, None]).sum() / n
    lq = (lpcf - beta * score).log_softmax(-1)
    if method == "diru":
        return paper_kl(lp, lq)
    if method == "target_to_student":
        return (lq.exp() * (lq - lp)).sum() / n
    raise ValueError(method)


def summarize(rows):
    result = {}
    for domain in DOMAINS:
        domain_rows = [r for r in rows if r["domain"] == domain]
        if not domain_rows:
            continue
        keys = ["p_base", "p_next", "logp_base", "logp_next", "tv", "kl", "acc_base", "acc_next"]
        result[domain] = {k: float(np.mean([r[k] for r in domain_rows])) for k in keys}
        for key in ("local_overlap", "utility_slope", "gold_logp_slope", "local_kl"):
            result[domain][key] = np.mean([r[key] for r in domain_rows], axis=0).tolist()
        entry = result[domain]
        entry["utility_change"] = entry["p_next"] - entry["p_base"]
        entry["nll_change"] = entry["logp_base"] - entry["logp_next"]
        entry["kl_quadratic_ratio"] = entry["local_kl"][-1] / (0.5 * WIDTHS[-1] ** 2 * entry["local_overlap"][-1])
    if "forget" in result:
        rate = -result["forget"]["gold_logp_slope"][-1]
        for entry in result.values():
            entry["fisher_per_forgetting_squared"] = entry["local_overlap"][-1] / rate ** 2 if rate > 0 else None
    return result


@torch.no_grad()
def evaluate(model, probes, vocab_size, set_alpha, result, save):
    for indices, ids, attn, mask in batches(probes, 2):
        predictions = {}
        for alpha in ALPHAS:
            set_alpha(alpha)
            logits = masked_logits(model, ids, attn, mask, vocab_size)
            predictions[alpha] = [z[probes[i]["content"].cuda()].double().log_softmax(-1)
                                  for i, z in zip(indices, logits)]
            del logits
        for j, i in enumerate(indices):
            state = probes[i]
            lp0, lp1 = predictions[0.0][j], predictions[1.0][j]
            p0, p1 = lp0.exp(), lp1.exp()
            gold = state["target"][state["content"]].cuda()[:, None]
            row = {k: state[k] for k in ("domain", "example", "index", "cluster", "t", "draw")}
            row.update({
                "n_content": int(state["content"].sum()),
                "p_base": float(p0.gather(-1, gold).mean()),
                "p_next": float(p1.gather(-1, gold).mean()),
                "logp_base": float(lp0.gather(-1, gold).mean()),
                "logp_next": float(lp1.gather(-1, gold).mean()),
                "acc_base": float((lp0.argmax(-1) == gold[:, 0]).double().mean()),
                "acc_next": float((lp1.argmax(-1) == gold[:, 0]).double().mean()),
                "tv": float(0.5 * (p1 - p0).abs().sum(-1).mean()),
                "kl": float((p0 * (lp0 - lp1)).sum(-1).mean()),
                "local_overlap": [], "utility_slope": [], "gold_logp_slope": [], "local_kl": [],
            })
            for width in WIDTHS:
                plus, minus = predictions[width][j], predictions[-width][j]
                derivative = (plus - minus) / (2 * width)
                row["local_overlap"].append(float((p0 * derivative.square()).sum(-1).mean()))
                row["gold_logp_slope"].append(float(derivative.gather(-1, gold).mean()))
                row["utility_slope"].append(float(((plus.exp() - minus.exp()) / (2 * width)).gather(-1, gold).mean()))
                row["local_kl"].append(float((p0 * (lp0 - plus)).sum(-1).mean()))
            result["rows"].append(row)
        del predictions
        save(False)
    result["summary"] = summarize(result["rows"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning

    started = time.time()
    fp32_exact()
    data = torch.load(args.states, map_location="cpu", weights_only=False)
    probes = []
    for domain in DOMAINS:
        pool = [s for s in data["states"] if s["domain"] == domain and s["kind"] == "grid"
                and s["draw"] == 0 and s["t"] in (0.5, 1.0)]
        picks = set(random.Random(0).sample(sorted({s["example"] for s in pool}), 16))
        probes.extend(s for s in pool if s["example"] in picks)
    held_out = {s["example"] for s in probes if s["domain"] == "forget"}
    pool = [s for s in data["states"] if s["domain"] == "forget" and s["kind"] == "grid"
            and s["t"] == 1.0 and s["example"] not in held_out]
    model, tokenizer = load_model(TEACHER, "float32")
    params = dict(model.named_parameters())
    vocab_size, beta, step_norm = data["vocab_size"], 10.0, 0.1
    shim = SimpleNamespace(processing_class=tokenizer, pad_id=tokenizer.pad_token_id,
                           _QUERY_KEEP=DiffusionSelectiveUnlearning._QUERY_KEEP)
    shim.prompt_mask = lambda ids, answer, attn: DiffusionSelectiveUnlearning.prompt_mask(shim, ids, answer, attn)
    output = {"meta": {
        "teacher": TEACHER, "states": args.states, "beta": beta, "step_norm": step_norm,
        "methods": METHODS, "seeds": [1, 2, 3], "probe_seed": 0, "widths": WIDTHS, "alphas": ALPHAS,
        "training": "8 forget examples x 2 independent t~U[0,1] draws per seed; unconditioned Bernoulli(t) masks; all masked response positions, including EOS; equal example/draw means",
        "counterfactual": "entity-surface K_H query masking, same corrupted response; no forced answer masks, no preserve term",
        "probes": "16 examples/domain x t=0.5,1; fixed saved draw=0; mean masked non-EOS content within state, equal states; nonempty-content-conditioned masks",
        "holdout": "training examples excluded from forget probes; not author-disjoint",
        "empty_mask": "zero loss; no redrawing or exclusion",
        "scope": "3 stochastic initial-gradient batches at one teacher; all methods reset to teacher; no optimizer trajectory, generation, or checkpoint saved",
        "forgetting_normalization": "O_R / f^2, f=-directional derivative of held-out forget mean content log-reference-probability; reported only when f>0; infinitesimal, not finite-step matched forgetting",
        "precision": "FP32 model/gradients, TF32 off, FP64 probabilities, BF16 stored direction/base, FP32 perturbations",
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
    }, "training": [], "results": []}

    def save(complete):
        output["meta"].update(complete=complete, elapsed_seconds=time.time() - started)
        with open(args.out + ".tmp", "w") as f:
            json.dump(output, f, indent=2, allow_nan=False)
        os.replace(args.out + ".tmp", args.out)

    for seed in (1, 2, 3):
        gen = torch.Generator().manual_seed(seed)
        training, targets, training_rows = [], [], []
        with torch.no_grad():
            for example in random.Random(seed).sample(pool, 8):
                ids, attn, block = example["ids"], example["attn"], example["mask"]
                query_mask = DiffusionSelectiveUnlearning.query_entity_mask(shim, ids[None], block[None], attn[None])[0]
                for draw in range(2):
                    t = float(torch.rand((), generator=gen))
                    mask = (torch.rand(len(ids), generator=gen) < t) & block
                    noised = torch.where(mask, tokenizer.mask_token_id, ids)
                    cf = torch.where(query_mask, tokenizer.mask_token_id, noised)
                    lp0 = log_probs(model, noised, attn, mask, vocab_size)
                    lpcf = log_probs(model, cf, attn, mask, vocab_size)
                    training.append({"noised": noised, "attn": attn, "mask": mask, "gold": ids[mask]})
                    targets.append((lp0.cpu(), lpcf.cpu()))
                    training_rows.append({
                        "example": example["example"], "index": example["index"], "cluster": example["cluster"],
                        "draw": draw, "t": t, "mask_positions": mask.nonzero().flatten().tolist(),
                        "query_mask_positions": query_mask.nonzero().flatten().tolist(),
                    })
            del lp0, lpcf
        output["training"].append({"seed": seed, "rows": training_rows})
        for method in METHODS:
            result = {"seed": seed, "method": method, "rows": []}
            output["results"].append(result)
            model.requires_grad_(True)
            model.gradient_checkpointing_enable()
            loss_before = 0.0
            for state, (lp0_cpu, lpcf_cpu) in zip(training, targets):
                lp = log_probs(model, state["noised"], state["attn"], state["mask"], vocab_size)
                loss = objective(method, lp, lp0_cpu.cuda(), lpcf_cpu.cuda(), state["gold"].cuda(), beta) / len(training)
                loss_before += float(loss.detach())
                loss.backward()
                del lp, loss
            gradient_norm = sum(float(p.grad.square().sum(dtype=torch.float64)) for p in params.values()) ** 0.5
            delta = {}
            with torch.no_grad():
                for name, param in params.items():
                    delta[name] = (-step_norm / gradient_norm * param.grad).to(torch.bfloat16)
                    param.grad = None
                delta_norm = sum(float(d.float().square().sum(dtype=torch.float64)) for d in delta.values()) ** 0.5
                base = {name: param.detach().to(torch.bfloat16) for name, param in params.items()}
            model.requires_grad_(False)
            model.gradient_checkpointing_disable()
            torch.cuda.empty_cache()

            @torch.no_grad()
            def set_alpha(alpha):
                for name, param in params.items():
                    param.copy_(base[name].float().add_(delta[name].float(), alpha=alpha))

            set_alpha(1.0)
            with torch.no_grad():
                loss_after = 0.0
                for state, (lp0_cpu, lpcf_cpu) in zip(training, targets):
                    lp = log_probs(model, state["noised"], state["attn"], state["mask"], vocab_size)
                    loss_after += float(objective(method, lp, lp0_cpu.cuda(), lpcf_cpu.cuda(), state["gold"].cuda(), beta)) / len(training)
                del lp
            result.update(gradient_norm=gradient_norm, delta_norm=delta_norm, loss_before=loss_before, loss_after=loss_after)
            print(f"DIRECTION seed={seed} method={method} loss={loss_before:.6f}->{loss_after:.6f} norm={gradient_norm:.6f}", flush=True)
            evaluate(model, probes, vocab_size, set_alpha, result, save)
            set_alpha(0.0)
            del base, delta
            torch.cuda.empty_cache()
            result["complete"] = True
            save(False)
            summary = result["summary"]
            ratio = summary["wf"]["local_overlap"][-1] / summary["retain"]["local_overlap"][-1]
            rate = -summary["forget"]["gold_logp_slope"][-1]
            print(f"DONE seed={seed} method={method} WF/retain={ratio:.6f} forget_rate={rate:.6f} elapsed={time.time()-started:.1f}s", flush=True)
        del training, targets
    save(True)
    print(f"COMPLETE elapsed={time.time()-started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
