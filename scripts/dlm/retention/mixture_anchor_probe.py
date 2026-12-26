"""Finite-step matched-forgetting probe for the DiRU mixture theorem.

Paper objective KL(p_student || q_beta), q_beta ~ p_cf * exp(-beta * s), s = (log p0 - log p_cf)_+, versus
suppression-only beta * E_p[s] and the anchor-only control KL(p_student || p_cf). Bernoulli(t)
response masks conditioned on nonempty masked non-EOS content; losses use all masked positions,
with no forced answer masks or preserve routing (this is NOT the trainer's KL(q || p) + routing
objective). One initial gradient per method at the frozen teacher; the update is a * u with u the
BF16-rounded unit descent direction. Amplitudes are scanned, then regula falsi approximately matches
common held-out forget-probe gold-NLL increases before re-evaluating all probes.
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
from check_paper_loss import log_probs
from compare_loss_directions import objective

METHODS = ["suppression", "counterfactual", "diru"]
DOMAINS = ["wf", "ra", "retain", "forget"]
AMPS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
FRACTIONS = [0.3, 0.8]  # matched targets as fractions of the largest forget NLL increase all methods reach
BETA, N_PROBE, N_TRAIN, TOL, MAX_ITERS = 10.0, 12, 6, 0.02, 6


@torch.no_grad()
def evaluate(model, states, vocab_size, teacher=None, train_targets=None, method=None):
    """Per-state content log-probs (teacher pass) or metrics against the teacher pass."""
    rows = [None] * len(states)
    for indices, ids, attn, mask in batches(states, 4):
        for i, z in zip(indices, masked_logits(model, ids, attn, mask, vocab_size)):
            s, lp_all = states[i], z.double().log_softmax(-1)
            lp = lp_all[s["content"].cuda()]
            if teacher is None:
                rows[i] = lp.cpu()
                continue
            lpt = teacher[i].cuda()
            gold = s["target"][s["content"]].cuda()[:, None]
            row = {k: s[k] for k in ("domain", "example", "t")}
            row.update(
                n=len(gold),
                dnll=float((lpt.gather(-1, gold) - lp.gather(-1, gold)).mean()),
                dp=float((lp.gather(-1, gold).exp() - lpt.gather(-1, gold).exp()).mean()),
                dacc=float(((lp.argmax(-1) == gold[:, 0]).double() - (lpt.argmax(-1) == gold[:, 0]).double()).mean()),
                kl=float((lpt.exp() * (lpt - lp)).sum(-1).mean()),
                tv=float(0.5 * (lpt.exp() - lp.exp()).abs().sum(-1).mean()),
                max_abs_logp_diff=float((lp - lpt).abs().max()),
            )
            if train_targets is not None:
                lp0, lpcf = (x.cuda() for x in train_targets[i])
                row["objective"] = float(objective(method, lp_all, lp0, lpcf, None, BETA))
            rows[i] = row
    return rows


def summarize(rows):
    out = {}
    for domain in sorted({r["domain"] for r in rows}):
        rs = [r for r in rows if r["domain"] == domain]
        out[domain] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ("domain", "example", "t")}
        out[domain]["max_abs_logp_diff"] = max(r["max_abs_logp_diff"] for r in rs)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--amps", type=float, nargs="+", default=AMPS)
    parser.add_argument("--targets", type=float, nargs="+", help="absolute forget dnll targets (default: FRACTIONS of common reach)")
    args = parser.parse_args()
    from trainer.dlm.unlearn.selective_unlearning import DiffusionSelectiveUnlearning

    started = time.time()
    fp32_exact()
    data = torch.load(args.states, map_location="cpu", weights_only=False)
    vocab_size = data["vocab_size"]
    probes = []
    for domain in DOMAINS:
        pool = [s for s in data["states"] if s["domain"] == domain and s["kind"] == "grid"
                and s["draw"] == 0 and s["t"] in (0.5, 1.0)]
        picks = set(random.Random(7).sample(sorted({s["example"] for s in pool}), N_PROBE))
        probes.extend(s for s in pool if s["example"] in picks)
    held_out = {s["example"] for s in probes if s["domain"] == "forget"}
    pool = [s for s in data["states"] if s["domain"] == "forget" and s["kind"] == "grid"
            and s["t"] == 1.0 and s["example"] not in held_out]
    model, tokenizer = load_model(TEACHER, "float32")
    params = dict(model.named_parameters())
    base = {n: p.detach().to(torch.bfloat16).cpu() for n, p in params.items()}
    bf16_roundtrip_exact = all(torch.equal(base[n].cuda().float(), p) for n, p in params.items())
    shim = SimpleNamespace(processing_class=tokenizer, pad_id=tokenizer.pad_token_id,
                           _QUERY_KEEP=DiffusionSelectiveUnlearning._QUERY_KEEP)
    shim.prompt_mask = lambda ids, answer, attn: DiffusionSelectiveUnlearning.prompt_mask(shim, ids, answer, attn)

    # Training states: same examples, masks and frozen teacher targets for every method.
    gen = torch.Generator().manual_seed(8)
    train, targets = [], []
    with torch.no_grad():
        for example in random.Random(8).sample(pool, N_TRAIN):
            ids, attn, block = example["ids"], example["attn"], example["mask"]
            query_mask = DiffusionSelectiveUnlearning.query_entity_mask(shim, ids[None], block[None], attn[None])[0]
            for t in (0.5, 1.0):
                while True:  # redraw only if no answer token is masked (content metric undefined)
                    mask = (torch.rand(len(ids), generator=gen) < t) & block
                    if (ids[mask] != tokenizer.eos_token_id).any():
                        break
                noised = torch.where(mask, tokenizer.mask_token_id, ids)
                cf = torch.where(query_mask, tokenizer.mask_token_id, noised)
                train.append({"domain": "train", "example": example["example"], "index": example["index"], "t": t,
                              "ids": ids, "attn": attn, "mask": mask, "noised": noised,
                              "content": ids[mask] != tokenizer.eos_token_id, "target": ids[mask],
                              "query_tokens": tokenizer.decode(ids[query_mask].tolist())})
                targets.append((log_probs(model, noised, attn, mask, vocab_size).cpu(),
                                log_probs(model, cf, attn, mask, vocab_size).cpu()))
        teacher_probe = evaluate(model, probes, vocab_size)
        teacher_train = evaluate(model, train, vocab_size)
    print(f"setup done; {len(probes)} probes, {len(train)} train states; elapsed={time.time() - started:.1f}s", flush=True)

    output = {"meta": {
        "teacher": TEACHER, "states": args.states, "beta": BETA, "methods": METHODS, "amplitudes": args.amps,
        "target_fractions": FRACTIONS, "tolerance_rel": TOL, "max_iters": MAX_ITERS,
        "objective": "paper KL(p_student || q_beta) [diru]; beta*E_p[s] [suppression]; KL(p_student || p_cf) [counterfactual]; "
                     "mean over train states of mean over all masked response positions incl. EOS; Bernoulli(t) masks "
                     "conditioned on nonempty masked non-EOS content; no forced answer masks; no preserve routing/term; "
                     "s and p_cf from the frozen teacher",
        "train": f"{N_TRAIN} forget examples (disjoint from forget probes, not author-disjoint) x t in (0.5, 1.0); seed 8; "
                 "K_H query-entity counterfactual",
        "probes": f"{N_PROBE} examples/domain x t in (0.5, 1.0), saved draw 0 (states.pt); seed 7; metrics are mean over "
                  "masked answer (non-EOS) positions per state, equal states",
        "update": "theta = theta0 + a*u, u = BF16(-g/||g||), g the FP32 full gradient at theta0; ||a*u|| = a*||u||",
        "matching": "forget-probe mean dnll (teacher gold logp - student gold logp) matched by regula falsi to targets; "
                    "forget probes are therefore matched by construction",
        "precision": "BF16 checkpoint loaded in FP32; FP32 forward/backward, TF32 off; FP64 log-softmax; BF16 stored "
                     "direction and base, FP32 perturbed weights",
        "bf16_roundtrip_exact": bf16_roundtrip_exact,
        "gpu": torch.cuda.get_device_name(), "torch_version": torch.__version__,
    }, "train_states": [{k: s[k] for k in ("example", "index", "t", "query_tokens")} | {"n_masked": int(s["mask"].sum())}
                        for s in train], "methods": {}}

    def save(complete):
        output["meta"].update(complete=complete, elapsed_seconds=time.time() - started)
        with open(args.out + ".tmp", "w") as f:
            json.dump(output, f, indent=2, allow_nan=False)
        os.replace(args.out + ".tmp", args.out)

    # Phase 1: one initial gradient per method, at the unchanged teacher.
    directions = {}
    model.requires_grad_(True)
    model.gradient_checkpointing_enable()
    for method in METHODS:
        loss_before = 0.0
        for state, (lp0, lpcf) in zip(train, targets):
            lp = log_probs(model, state["noised"], state["attn"], state["mask"], vocab_size)
            loss = objective(method, lp, lp0.cuda(), lpcf.cuda(), None, BETA) / len(train)
            loss_before += float(loss.detach())
            loss.backward()
            del lp, loss
        with torch.no_grad():
            gnorm = sum(float(p.grad.square().sum(dtype=torch.float64)) for p in params.values()) ** 0.5
            directions[method], dot, unorm2 = {}, 0.0, 0.0
            for name, p in params.items():
                u = (-p.grad / gnorm).to(torch.bfloat16)
                dot -= float((p.grad * u.float()).sum(dtype=torch.float64))
                unorm2 += float(u.float().square().sum(dtype=torch.float64))
                directions[method][name] = u.cpu()
                p.grad = None
        output["methods"][method] = {"loss_before": loss_before, "gradient_norm": gnorm, "u_norm": unorm2 ** 0.5,
                                     "cos_fp32_gradient_vs_bf16_u": dot / (gnorm * unorm2 ** 0.5)}
        print(f"GRAD {method} loss={loss_before:.6f} |g|={gnorm:.6f} elapsed={time.time() - started:.1f}s", flush=True)
        save(False)
    model.requires_grad_(False)
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    with torch.no_grad():  # direction cosines and the identity g_diru = g_cf + g_supp at the teacher
        g = {k: output["methods"][k]["gradient_norm"] for k in METHODS}
        dots = {(a, b): 0.0 for i, a in enumerate(METHODS) for b in METHODS[i:]}
        resid = 0.0
        for name in params:
            v = {k: directions[k][name].cuda().float() for k in METHODS}
            for a, b in dots:
                dots[a, b] += float((v[a] * v[b]).sum(dtype=torch.float64))
            resid += float((g["diru"] * v["diru"] - g["counterfactual"] * v["counterfactual"]
                            - g["suppression"] * v["suppression"]).square().sum(dtype=torch.float64))
        output["direction_cosines"] = {f"{a}|{b}": dots[a, b] / (dots[a, a] * dots[b, b]) ** 0.5
                                       for a, b in dots if a != b}
        output["identity_rel_residual"] = resid ** 0.5 / g["diru"]
    print("COSINES", output["direction_cosines"], "identity residual", output["identity_rel_residual"], flush=True)
    base = {n: b.cuda() for n, b in base.items()}
    forget = [s for s in probes if s["domain"] == "forget"]
    teacher_forget = [teacher_probe[i] for i, s in enumerate(probes) if s["domain"] == "forget"]

    def load_direction(method):
        return {n: u.cuda() for n, u in directions[method].items()}

    @torch.no_grad()
    def set_amp(u, a):
        for name, p in params.items():
            p.copy_(base[name].float().add_(u[name].float(), alpha=a))

    def full_eval(method, u, a):
        set_amp(u, a)
        probe_rows = evaluate(model, probes, vocab_size, teacher_probe)
        train_rows = evaluate(model, train, vocab_size, teacher_train, targets, method)
        return {"amplitude": a, "update_norm": a * output["methods"][method]["u_norm"],
                "summary": summarize(probe_rows), "train": summarize(train_rows)["train"],
                "rows": probe_rows, "train_rows": train_rows}

    # Phase 2: amplitude scan (unnormalised effects at common update norms).
    for method in METHODS:
        u = load_direction(method)
        output["methods"][method]["scan"] = [full_eval(method, u, a) for a in args.amps]
        set_amp(u, 0.0)
        del u
        scan = output["methods"][method]["scan"]
        print(f"SCAN {method} forget dnll=" + " ".join(f"{s['amplitude']}:{s['summary']['forget']['dnll']:.4f}" for s in scan)
              + f" zero max|dlogp|={max(v['max_abs_logp_diff'] for v in scan[0]['summary'].values()):.3g}"
              + f" train={scan[0]['train']['max_abs_logp_diff']:.3g} elapsed={time.time() - started:.1f}s", flush=True)
        save(False)

    # Phase 3: finite-step matched forgetting on the held-out forget probes.
    reach = {m: max(s["summary"]["forget"]["dnll"] for s in output["methods"][m]["scan"]) for m in METHODS}
    common = min(reach.values())
    output["matching"] = {"max_forget_dnll_in_scan": reach, "common_reach": common,
                          "targets": args.targets or ([f * common for f in FRACTIONS] if common > 0 else [])}
    for method in METHODS:
        u = load_direction(method)
        scan = [(s["amplitude"], s["summary"]["forget"]["dnll"]) for s in output["methods"][method]["scan"]]
        output["methods"][method]["matched"] = []
        for target in output["matching"]["targets"]:
            k = next((k for k, (_, f) in enumerate(scan) if k > 0 and f >= target), None)
            if k is None:
                output["methods"][method]["matched"].append({"target": target, "status": "not reached in scan"})
                print(f"MATCH {method} target={target:.4f} NOT REACHED", flush=True)
                continue
            lo, hi, iters = scan[k - 1], scan[k], []
            for _ in range(MAX_ITERS):
                a = lo[0] + (target - lo[1]) * (hi[0] - lo[0]) / (hi[1] - lo[1])
                set_amp(u, a)
                f = summarize(evaluate(model, forget, vocab_size, teacher_forget))["forget"]["dnll"]
                iters.append([a, f])
                if abs(f - target) <= TOL * target:
                    break
                lo, hi = ((a, f), hi) if f < target else (lo, (a, f))
            a = min(iters, key=lambda x: abs(x[1] - target))[0]
            result = full_eval(method, u, a)
            f = result["summary"]["forget"]["dnll"]
            result.update(target=target, iterations=iters, achieved=f, rel_mismatch=(f - target) / target,
                          converged=abs(f - target) <= TOL * target)
            output["methods"][method]["matched"].append(result)
            print(f"MATCH {method} target={target:.4f} a={a:.4f} achieved={f:.4f} "
                  + " ".join(f"{d}:{result['summary'][d]['dnll']:.4f}" for d in DOMAINS)
                  + f" elapsed={time.time() - started:.1f}s", flush=True)
            save(False)
        set_amp(u, 0.0)
        del u

    # Paired (per probe example, both t averaged) differences in dnll at matched forgetting.
    pairs = {}
    for j, target in enumerate(output["matching"]["targets"]):
        if any("rows" not in output["methods"][m]["matched"][j] for m in METHODS):
            continue
        per = {}
        for method in METHODS:
            per[method] = {}
            for r in output["methods"][method]["matched"][j]["rows"]:
                per[method].setdefault((r["domain"], r["example"]), []).append(r["dnll"])
        for a, b in (("diru", "suppression"), ("diru", "counterfactual"), ("suppression", "counterfactual")):
            for domain in DOMAINS:
                d = [np.mean(per[a][k]) - np.mean(per[b][k]) for k in per[a] if k[0] == domain]
                pairs[f"target{j}|{a}-{b}|{domain}"] = {"mean": float(np.mean(d)),
                                                         "se": float(np.std(d, ddof=1) / len(d) ** 0.5), "n": len(d)}
    output["paired_dnll_differences"] = pairs
    save(True)
    print(json.dumps(pairs, indent=1), flush=True)
    print(f"COMPLETE elapsed={time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
