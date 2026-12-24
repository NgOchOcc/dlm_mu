"""One initial-gradient diagnostic for the paper's KL(p_student || q_beta).

All masked response positions, ordinary diffusion masks, no preserve loss.
No checkpoint is trained/saved. The finite-difference probe reuses the path
estimator from check_path_bound.py; its quadrature is not a certificate.
"""

import argparse
import json
import os
import random
import time
from types import SimpleNamespace

import torch

from common import TEACHER, batches, fp32_exact, load_model, masked_logits
from check_path_bound import ALPHAS, CENTERS, DOMAINS, SCALES, WIDTHS, ratio_bootstrap, summarize


def check_identities():
    gen = torch.Generator().manual_seed(0)
    loss_error = gradient_error = 0.0
    for beta in (0.0, 1.0, 10.0, 100.0):
        logits = torch.randn(5, 13, generator=gen, dtype=torch.float64, requires_grad=True)
        lp = logits.log_softmax(-1)
        lpcf = torch.randn(5, 13, generator=gen, dtype=torch.float64).log_softmax(-1)
        score = (lp.detach() - lpcf).clamp_min(0)
        target_logits = lpcf - beta * score
        lq = target_logits.log_softmax(-1)
        loss = (lp.exp() * (lp - lq)).sum(-1).mean()
        expanded = ((lp.exp() * (lp - lpcf)).sum(-1)
                    + beta * (lp.exp() * score).sum(-1) + target_logits.logsumexp(-1)).mean()
        grad = torch.autograd.grad(loss, logits)[0]
        h = lp.detach() - lpcf + beta * score
        analytic = lp.detach().exp() * (h - (lp.detach().exp() * h).sum(-1, keepdim=True)) / len(lp)
        torch.testing.assert_close(loss, expanded, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(grad, analytic, atol=1e-12, rtol=1e-12)
        loss_error = max(loss_error, float((loss - expanded).abs().detach()))
        gradient_error = max(gradient_error, float((grad - analytic).abs().max()))
    return {"max_loss_abs_error": loss_error, "max_logit_gradient_abs_error": gradient_error}


def log_probs(model, ids, attn, mask, vocab_size):
    logits = model(input_ids=ids[None].cuda(), attention_mask=attn[None].cuda()).logits
    return logits[0, mask.cuda(), :vocab_size].double().log_softmax(-1)


def paper_kl(lp, lq):
    # The paper's per-example mask average; an empty mask contributes zero.
    return (lp.exp() * (lp - lq)).sum() / max(1, len(lp))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--beta", type=float, default=10.0)
    parser.add_argument("--step-norm", type=float, default=0.1)
    args = parser.parse_args()
    from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning

    started = time.time()
    fp32_exact()
    identity_checks = check_identities()
    data = torch.load(args.states, map_location="cpu", weights_only=False)
    vocab_size = data["vocab_size"]
    probes = []
    for domain in DOMAINS:
        pool = [s for s in data["states"] if s["domain"] == domain and s["kind"] == "grid"
                and s["draw"] == 0 and s["t"] in (0.5, 1.0)]
        picks = set(random.Random(0).sample(sorted({s["example"] for s in pool}), 8))
        probes.extend(s for s in pool if s["example"] in picks)
    held_out = {s["example"] for s in probes if s["domain"] == "forget"}
    pool = [s for s in data["states"] if s["domain"] == "forget" and s["kind"] == "grid"
            and s["t"] == 1.0 and s["example"] not in held_out]
    training_examples = random.Random(1).sample(pool, 8)
    model, tokenizer = load_model(TEACHER, "float32")
    params = dict(model.named_parameters())
    shim = SimpleNamespace(processing_class=tokenizer, pad_id=tokenizer.pad_token_id,
                           _QUERY_KEEP=DiffusionSelectiveUnlearning._QUERY_KEEP)
    shim.prompt_mask = lambda ids, answer, attn: DiffusionSelectiveUnlearning.prompt_mask(shim, ids, answer, attn)
    gen = torch.Generator().manual_seed(1)
    training, targets, training_rows = [], [], []
    with torch.no_grad():
        for example in training_examples:
            ids, attn, block = example["ids"], example["attn"], example["mask"]
            query_mask = DiffusionSelectiveUnlearning.query_entity_mask(shim, ids[None], block[None], attn[None])[0]
            for draw in range(2):
                t = float(torch.rand((), generator=gen))
                mask = (torch.rand(len(ids), generator=gen) < t) & block
                noised = torch.where(mask, tokenizer.mask_token_id, ids)
                cf = torch.where(query_mask, tokenizer.mask_token_id, noised)
                lp0 = log_probs(model, noised, attn, mask, vocab_size)
                lpcf = log_probs(model, cf, attn, mask, vocab_size)
                score = (lp0 - lpcf).clamp_min(0)
                target_logits = lpcf - args.beta * score
                lq = target_logits.log_softmax(-1)
                training.append({"noised": noised, "attn": attn, "mask": mask})
                targets.append(lq.cpu())
                training_rows.append({
                    "example": example["example"], "index": example["index"], "draw": draw, "t": t,
                    "mask_positions": mask.nonzero().flatten().tolist(),
                    "query_mask_positions": query_mask.nonzero().flatten().tolist(),
                    "masked_query_tokens": tokenizer.decode(ids[query_mask].tolist()),
                    "loss_before": float(paper_kl(lp0, lq)),
                    "counterfactual_kl": float(paper_kl(lp0, lpcf)),
                    "suppression": float(args.beta * (lp0.exp() * score).sum() / max(1, len(lp0))),
                    "log_normalizer": float(target_logits.logsumexp(-1).sum() / max(1, len(lp0))),
                })
                print(f"target {len(training)}/16; masked={int(mask.sum())}; t={t:.4f}", flush=True)
        del lp0, lpcf, score, target_logits, lq

    model.requires_grad_(True)
    model.gradient_checkpointing_enable()
    for j, (state, target) in enumerate(zip(training, targets)):
        lp = log_probs(model, state["noised"], state["attn"], state["mask"], vocab_size)
        loss = paper_kl(lp, target.cuda()) / len(training)
        loss.backward()
        print(f"gradient {j + 1}/{len(training)}; elapsed={time.time() - started:.1f}s", flush=True)
        del lp, loss
    gradient_norm = sum(float(p.grad.square().sum(dtype=torch.float64)) for p in params.values()) ** 0.5
    eta = args.step_norm / gradient_norm
    delta, inner_product = {}, 0.0
    with torch.no_grad():
        for name, param in params.items():
            delta[name] = (-eta * param.grad).to(torch.bfloat16)
            inner_product += float((param.grad * delta[name].float()).sum(dtype=torch.float64))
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
        for state, target, row in zip(training, targets, training_rows):
            lp = log_probs(model, state["noised"], state["attn"], state["mask"], vocab_size)
            row["loss_after"] = float(paper_kl(lp, target.cuda()))
        del lp
    loss_before = sum(r["loss_before"] for r in training_rows) / len(training_rows)
    loss_after = sum(r["loss_after"] for r in training_rows) / len(training_rows)
    print(f"Paper loss: {loss_before:.9f} -> {loss_after:.9f}; gradient norm={gradient_norm:.9f}", flush=True)
    meta = {
        "teacher": TEACHER, "states": args.states, "beta": args.beta,
        "objective": "mean examples, mean all masked response positions, KL(p_student || q_beta); no preserve loss",
        "training_distribution": "8 forget examples disjoint from forget probes; 2 independent t~U[0,1] draws each; unconditioned Bernoulli(t) response masks",
        "query_counterfactual": "entity-surface heuristic K_H; no additional answer masking",
        "empty_mask": "zero loss, without discarding or redrawing the state",
        "train_seed": 1, "probe_seed": 0, "gradient_norm": gradient_norm,
        "nominal_step_norm": args.step_norm, "sgd_step_size": eta, "delta_norm": delta_norm,
        "gradient_delta_inner_product": inner_product,
        "gradient_delta_cosine": inner_product / (gradient_norm * delta_norm),
        "loss_before": loss_before, "loss_after": loss_after, "identity_checks": identity_checks,
        "precision": "BF16 teacher loaded in FP32; FP32 full-parameter gradient; TF32 off; FP64 probabilities; BF16 stored direction; FP32 perturbations",
        "scope": "one norm-scaled initial gradient, not a trained checkpoint or the paper optimizer trajectory",
        "position_weighting": "probes: mean masked non-EOS positions per state, equal states; training: all masked positions including EOS",
        "probe_distribution": "8 examples/domain; t=0.5,1.0; saved draw=0; fixed reference answers; nonempty-content-conditioned masks",
        "centers": CENTERS, "widths": WIDTHS, "scales": SCALES, "alphas": ALPHAS,
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
    }
    rows = []

    def save(complete):
        output = {"meta": {**meta, "complete": complete, "elapsed_seconds": time.time() - started},
                  "training_rows": training_rows, "rows": rows, "summary": summarize(rows, delta_norm)}
        if complete:
            output["wf_ra_overlap_ratio"] = ratio_bootstrap(rows)
        with open(args.out + ".tmp", "w") as f:
            json.dump(output, f, indent=2, allow_nan=False)
        os.replace(args.out + ".tmp", args.out)
        return output

    save(False)
    with torch.no_grad():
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
                target = state["target"][state["content"]].cuda()[:, None]
                local_overlap, local_kl = [], []
                for scale in SCALES:
                    derivative = (predictions[scale][j] - predictions[-scale][j]) / (2 * scale)
                    local_overlap.append(float((p0 * derivative.square()).sum(-1).mean()))
                    local_kl.append(float((p0 * (lp0 - predictions[scale][j])).sum(-1).mean()))
                path_overlap = []
                for width in WIDTHS:
                    values = []
                    for center in CENTERS:
                        derivative = (predictions[center + width][j]
                                      - predictions[center - width][j]) / (2 * width)
                        values.append(float((predictions[center][j].exp() * derivative.square()).sum(-1).mean()))
                    path_overlap.append(values)
                rows.append({
                    **{key: state[key] for key in ("domain", "example", "index", "cluster", "t", "draw")},
                    "n_content": int(state["content"].sum()),
                    "p_base": float(p0.gather(-1, target).mean()),
                    "p_next": float(p1.gather(-1, target).mean()),
                    "tv": float(0.5 * (p1 - p0).abs().sum(-1).mean()),
                    "local_kl": local_kl, "local_overlap": local_overlap, "path_overlap": path_overlap,
                })
            del predictions
            save(False)
            print(f"{len(rows)}/{len(probes)} probe states; elapsed={time.time() - started:.1f}s", flush=True)
    output = save(True)
    print(json.dumps({"summary": output["summary"], "wf_ra_overlap_ratio": output["wf_ra_overlap_ratio"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
