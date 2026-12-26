"""CPU checks of the DiRU mixture-retention theorem; no language-model training.

Run from the repository root with the dllm_unlearn Python environment.
Outputs go to runs/<datetime>, including every seed and failed match.
"""

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import torch


def kl(p, q):
    return (torch.special.xlogy(p, p) - torch.special.xlogy(p, q)).sum(-1)


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


def mixture(s, f, weight):
    # Disjoint supports, not a full-vocabulary softmax approximation to A1.
    return torch.cat((weight * s, (1 - weight) * f), -1)


def target(p0, ablated, beta):
    score = (p0.log() - ablated.log()).clamp_min(0)
    return (ablated.log() - beta * score).softmax(-1), score


def randomized_checks():
    gen = torch.Generator().manual_seed(0)
    n, contexts, width = 2048, 4, 3

    def normal(*shape):
        return torch.randn(*shape, generator=gen)

    s0, f0 = normal(n, contexts, width).softmax(-1), normal(n, contexts, width).softmax(-1)
    sn, fn = normal(n, contexts, width).softmax(-1), normal(n, contexts, width).softmax(-1)
    r0, rn = normal(n, contexts, 2 * width).softmax(-1), normal(n, contexts, 2 * width).softmax(-1)
    wf, wr = normal(n, contexts).softmax(-1), normal(n, contexts).softmax(-1)
    coverage = (wr / wf).amax(-1)
    lf = 0.1 + 0.8 * torch.rand(n, 1, 1, generator=gen)
    lr = torch.rand(n, 1, 1, generator=gen)
    lr[0], lr[1] = 0, 1  # Retained mixtures at both boundary weights.
    la = 0.1 + 0.8 * torch.rand(n, contexts, 1, generator=gen)
    beta = torch.tensor([0.0, 0.5, 2.0, 8.0]).repeat(n // 4)[:, None, None]
    p0, pn = mixture(s0, f0, lf), mixture(sn, fn, lf)
    s0_full, sn_full = torch.cat((s0, torch.zeros_like(s0)), -1), torch.cat((sn, torch.zeros_like(sn)), -1)
    retain0 = lr * s0_full + (1 - lr) * r0
    drift_exact = (wr * tv(lr * sn_full + (1 - lr) * r0, retain0)).sum(-1)
    drift_general = (wr * tv(lr * sn_full + (1 - lr) * rn, retain0)).sum(-1)
    factual_drift = (wr * tv(rn, r0)).sum(-1)
    rows = []
    for distortion in (0.0, 0.25):
        sa = (s0.log() + distortion * normal(n, contexts, width)).softmax(-1)
        cf = mixture(sa, normal(n, contexts, width).softmax(-1), la)
        q, _ = target(p0, cf, beta)
        a = q[..., :width].sum(-1)
        qs, qf = q[..., :width] / a[..., None], q[..., width:] / (1 - a[..., None])
        gate_p = torch.cat((lf.expand(-1, contexts, -1), (1 - lf).expand(-1, contexts, -1)), -1)
        gate_q = torch.stack((a, 1 - a), -1)
        epsilon = (wf * tv(qs, s0).square()).sum(-1).sqrt()
        if distortion == 0:
            torch.testing.assert_close(qs, s0, atol=1e-12, rtol=1e-12)
        for order in ("student_to_target", "target_to_student"):
            if order == "student_to_target":
                per_loss, floor = kl(pn, q), kl(gate_p, gate_q)
                chain = floor + lf[..., 0] * kl(sn, qs) + (1 - lf[..., 0]) * kl(fn, qf)
                coefficient = lf[:, 0, 0]
            else:
                per_loss, floor = kl(q, pn), kl(gate_q, gate_p)
                chain = floor + a * kl(qs, sn) + (1 - a) * kl(qf, fn)
                coefficient = a.amin(-1)
            torch.testing.assert_close(per_loss, chain, atol=1e-10, rtol=1e-10)
            excess = (wf * (per_loss - floor)).sum(-1)
            assert float(excess.min()) >= -1e-12
            structural_bound = (coverage.sqrt() * ((excess.clamp_min(0) / (2 * coefficient)).sqrt() + epsilon)).clamp_max(1)
            exact_bound = lr[:, 0, 0] * structural_bound
            general_bound = exact_bound + (1 - lr[:, 0, 0]) * factual_drift
            assert bool((drift_exact <= exact_bound + 1e-12).all())
            assert bool((drift_general <= general_bound + 1e-12).all())
            rows.append({
                "order": order, "ablation_logit_distortion": distortion, "configurations": n,
                "max_chain_rule_error": float((per_loss - chain).abs().max()),
                "max_target_structural_tv": float(tv(qs, s0).max()),
                "max_drift_minus_bound": float(torch.maximum(drift_exact - exact_bound, drift_general - general_bound).max()),
                "nonvacuous_structural_bound_fraction": float((structural_bound < 1).double().mean()),
            })
    return rows


def counterexamples():
    t = torch.tensor
    # Static distribution examples: not asserted to be GD trajectories from p0.
    overlap_p0 = t([0.45, 0.45, 0.10])
    overlap_pn = 0.5 * t([0.9, 0.1, 0.0]) + 0.5 * t([0.0, 0.8, 0.2])
    torch.testing.assert_close(overlap_pn, overlap_p0, atol=1e-15, rtol=1e-15)
    rows = [
        {"assumption_removed": "A1: identifiable structural support", "loss": float(kl(overlap_pn, overlap_p0)),
         "retained_tv": float(tv(t([0.9, 0.1]), t([0.5, 0.5]))), "incorrect_bound": 0.0},
        {"assumption_removed": "A2: structural anchor fidelity", "loss": float(kl(t([0.4, 0.1, 0.5]), t([0.4, 0.1, 0.5]))),
         "retained_tv": float(tv(t([0.8, 0.2]), t([0.5, 0.5]))), "incorrect_bound": 0.0},
        {"assumption_removed": "A3: structural context coverage", "loss": 0.0,
         "retained_tv": float(tv(t([0.9, 0.1]), t([0.5, 0.5]))), "incorrect_bound": 0.0},
        {"assumption_removed": "A4: retained-fact isolation", "loss": float(kl(t([0.5, 0.05, 0.45]), t([0.5, 0.05, 0.45]))),
         "retained_tv": float(tv(t([0.5, 0.05, 0.45]), t([0.5, 0.25, 0.25]))), "incorrect_bound": 0.0},
    ]
    a, lf = 0.001, 0.5
    s0, sn = t([0.5, 0.5]), t([0.999, 0.001])
    q, pn = mixture(s0, t([1.0]), a), mixture(sn, t([1.0]), lf)
    floor = kl(t([a, 1 - a]), t([lf, 1 - lf]))
    excess = kl(q, pn) - floor
    rows.append({"assumption_removed": "using lambda_f instead of target structural mass in KL(q||p)",
                 "loss": float(kl(q, pn)), "excess_loss": float(excess),
                 "retained_tv": float(tv(sn, s0)), "incorrect_bound": float((excess / (2 * lf)).sqrt()),
                 "correct_bound": min(1.0, float((excess / (2 * a)).sqrt()))})
    for row in rows:
        assert row["retained_tv"] > row["incorrect_bound"] + 1e-8
    return rows


def train_toy(seed, method, mode, rho, steps):
    gen = torch.Generator().manual_seed(seed)
    s0 = (0.5 * torch.randn(4, 3, generator=gen)).softmax(-1)
    f0 = (torch.tensor([2.0, 0.0, 0.0]) + 0.15 * torch.randn(4, 3, generator=gen)).softmax(-1)
    r0 = (0.4 * torch.randn(4, 3, generator=gen)).softmax(-1)
    ds, df, dr = torch.tensor([-1.0, 0.0, 1.0]), torch.tensor([-1.0, 1.0, 1.0]), torch.tensor([1.0, 0.0, -1.0])
    wf, wr = torch.tensor([0.1, 0.2, 0.3, 0.4]), torch.tensor([0.4, 0.3, 0.2, 0.1])
    lf, lr, la, beta, eta, lipschitz = 0.5, 0.6, 0.7, 2.0, 0.2, 1.0
    coverage = float((wr / wf).max())
    p0 = mixture(s0, f0, lf)
    cf = mixture(s0, (f0.log() + 1.1 * df).softmax(-1), la)
    q, score = target(p0, cf, beta)
    a = q[:, :3].sum(-1)
    gate_p, gate_q = torch.tensor([lf, 1 - lf]).expand(4, -1), torch.stack((a, 1 - a), -1)
    floors = {"student_to_target": float((wf * kl(gate_p, gate_q)).sum()),
              "target_to_student": float((wf * kl(gate_q, gate_p)).sum())}
    retain0 = mixture(s0, r0, lr)
    gold0 = float((wf * p0[:, 3]).sum())

    def distributions(theta):
        u, v, r = theta
        shift = v if mode == "split" else u + (v if mode == "shared" else 0) + rho * r
        s = (s0.log() + u * ds).softmax(-1)
        f = (f0.log() + shift * df).softmax(-1)
        retained = (r0.log() + r * dr).softmax(-1)
        return mixture(s, f, lf), mixture(s, retained, lr), retained

    @torch.no_grad()
    def measure(theta, path_r):
        p, retained, r = distributions(theta)
        losses = {"student_to_target": float((wf * kl(p, q)).sum()),
                  "target_to_student": float((wf * kl(q, p)).sum())}
        factual = float((wr * tv(r, r0)).sum())
        drift = float((wr * tv(retained, retain0)).sum())
        endpoint = min(1.0, lipschitz * float(theta[2].abs()))
        bounds = {}
        for order, coefficient in (("student_to_target", lf), ("target_to_student", float(a.min()))):
            excess = max(0.0, losses[order] - floors[order])
            bounds[order] = lr * min(1.0, (coverage * excess / (2 * coefficient)) ** 0.5) + (1 - lr) * endpoint
            assert drift <= bounds[order] + 1e-10
        assert factual <= endpoint + 1e-12
        assert endpoint <= min(1.0, lipschitz * path_r) + 1e-12
        if rho == 0:
            assert factual < 1e-12
        if mode == "split":
            assert drift < 1e-12
        return {"forget_gold_probability": float((wf * p[:, 3]).sum()), "retained_tv": drift,
                "factual_tv": factual, "factual_endpoint_bound": endpoint, "factual_path_bound": min(1.0, lipschitz * path_r),
                "reverse_loss": losses["student_to_target"], "forward_loss": losses["target_to_student"],
                "reverse_bound": bounds["student_to_target"], "forward_bound": bounds["target_to_student"],
                "parameters": theta.tolist()}

    theta, path_r = torch.zeros(3, requires_grad=True), 0.0
    fractions = (0.75, 0.5, 0.25, 0.1, 0.05)
    matched = {str(fraction): None for fraction in fractions}
    previous = measure(theta, path_r)
    initial, trace = previous, [{"step": 0, **previous}]
    peak_drift = 0.0
    for step in range(1, steps + 1):
        p, _, _ = distributions(theta)
        if method == "suppression":
            loss = beta * (wf * (p * score).sum(-1)).sum()
        else:
            loss = (wf * (kl(p, q) if method == "student_to_target" else kl(q, p))).sum()
        gradient, = torch.autograd.grad(loss, theta)
        next_theta = (theta - eta * gradient).detach()
        next_path = path_r + eta * float(gradient[2].abs())
        current = measure(next_theta, next_path)
        peak_drift = max(peak_drift, current["retained_tv"])
        for fraction in fractions:
            threshold = fraction * gold0
            if matched[str(fraction)] is None and previous["forget_gold_probability"] > threshold >= current["forget_gold_probability"]:
                lo, hi = 0.0, 1.0
                with torch.no_grad():
                    for _ in range(45):
                        mid = (lo + hi) / 2
                        candidate = theta + mid * (next_theta - theta)
                        prob = float((wf * distributions(candidate)[0][:, 3]).sum())
                        if prob > threshold:
                            lo = mid
                        else:
                            hi = mid
                    alpha = (lo + hi) / 2
                    point = measure(theta + alpha * (next_theta - theta), path_r + alpha * (next_path - path_r))
                assert abs(point["forget_gold_probability"] - threshold) < 1e-12
                matched[str(fraction)] = {"step": step - 1 + alpha, **point}
        if step % 25 == 0 or step == steps:
            trace.append({"step": step, **current})
        theta, path_r, previous = next_theta.requires_grad_(True), next_path, current
    return {"seed": seed, "method": method, "mode": mode, "rho": rho, "steps": steps,
            "reverse_floor": floors["student_to_target"], "forward_floor": floors["target_to_student"],
            "a_min": float(a.min()), "C": coverage, "initial": initial, "final": current,
            "matched": matched, "peak_retained_tv": peak_drift, "trace": trace}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--steps", type=int, default=800)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    started = time.time()
    result = {"meta": {"scope": "synthetic finite mixtures, CPU float64; not evidence of modularity in LLaDA",
                       "torch_version": torch.__version__, "seeds": list(range(args.seeds)), "steps": args.steps,
                       "lambda_f": 0.5, "lambda_r": 0.6, "lambda_A": 0.7, "beta": 2.0, "learning_rate": 0.2,
                       "retained_fact_lipschitz_constant": 1.0, "matching": "first crossing, last GD step shortened by bisection"},
              "randomized": randomized_checks(), "counterexamples": counterexamples(), "training": []}
    scenarios = [("split", 0.0), ("shared", 0.0), ("shared", 0.1), ("shared", 0.3), ("shared", 1.0), ("tied", 0.0)]
    for seed in range(args.seeds):
        for mode, rho in scenarios:
            for method in ("student_to_target", "target_to_student", "suppression"):
                row = train_toy(seed, method, mode, rho, args.steps)
                result["training"].append(row)
        print(f"seed={seed} completed; elapsed={time.time() - started:.1f}s", flush=True)
    result["meta"]["elapsed_seconds"] = time.time() - started
    result["meta"]["complete"] = True
    (args.out / "mixture_sanity.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    fields = ["seed", "mode", "rho", "method", "fraction", "matched", "step", "forget_gold_probability", "retained_tv",
              "factual_tv", "factual_endpoint_bound", "reverse_bound", "forward_bound"]
    with (args.out / "matched.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in result["training"]:
            for fraction, point in run["matched"].items():
                row = {key: run[key] for key in ("seed", "mode", "rho", "method")}
                row.update(fraction=fraction, matched=point is not None)
                if point is not None:
                    row.update({key: point[key] for key in fields if key in point})
                writer.writerow(row)
    print(f"PASS: randomized identities/bounds, assumption counterexamples, {len(result['training'])} GD trajectories -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
