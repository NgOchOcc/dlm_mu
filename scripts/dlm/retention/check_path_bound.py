"""Numerical one-step check of the predictive-path and local-KL results in docs/ood_retention.md.

Uses saved BF16 checkpoints/deltas, FP32 perturbations, and FP64 probability
arithmetic. The quadrature/finite differences are estimates, not certificates.
Only masked non-EOS content positions of fixed reference answers are evaluated.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file

from common import batches, fp32_exact, load_model, masked_logits

CENTERS = [0.0, 0.25, 0.5, 0.75, 1.0]
WIDTHS = [0.125, 0.0625]
SCALES = [1.0, 0.5, 0.25, 0.125, 0.0625]
ALPHAS = sorted({0.0, 1.0, *SCALES, *[-a for a in SCALES],
                 *CENTERS, *[c + sign * h for c in CENTERS
                             for h in WIDTHS for sign in (-1, 1)]})
DOMAINS = ["wf", "ra", "retain", "forget"]


def path_integrals(overlap):
    """Half the integral of sqrt(E_R O_z), not E_R sqrt(O_z)."""
    speed = np.sqrt(np.asarray(overlap))
    return {
        "simpson_5": float((speed[0] + 4 * speed[1] + 2 * speed[2]
                            + 4 * speed[3] + speed[4]) / 24),
        "simpson_3": float((speed[0] + 4 * speed[2] + speed[4]) / 12),
        "trapezoid_5": float((speed[0] / 2 + speed[1:4].sum()
                              + speed[4] / 2) / 8),
    }


def summarize(rows, delta_norm):
    result = {}
    for domain in DOMAINS:
        group = [r for r in rows if r["domain"] == domain]
        if not group:
            continue
        mean = lambda key: np.mean([r[key] for r in group], axis=0)
        overlap = mean("local_overlap")
        kl = mean("local_kl")
        paths = [path_integrals(values) for values in mean("path_overlap")]
        tv, du = float(mean("tv")), float(mean("p_next") - mean("p_base"))
        bound = paths[-1]["simpson_5"]
        result[domain] = {
            "states": len(group),
            "examples": len({r["example"] for r in group}),
            "mean_masked_content_positions": float(mean("n_content")),
            "p_base": float(mean("p_base")), "p_next": float(mean("p_next")),
            "utility_change": du, "tv": tv,
            "kl": float(kl[0]),
            "local_overlap": overlap.tolist(),
            "normalized_overlap": (overlap / delta_norm ** 2).tolist(),
            "kl_quadratic_ratio": (kl / (0.5 * np.square(SCALES) * overlap)).tolist(),
            "path_estimates_by_fd_width": paths,
            "tv_over_path_estimate": tv / bound,
            "utility_le_tv": abs(du) <= tv + 1e-12,
            "tv_le_estimated_path": tv <= bound,
        }
    return result


def ratio_bootstrap(rows):
    """WF/RA sensitivity ratio, resampling examples rather than tokens/states."""
    values = {}
    for domain in ("wf", "ra"):
        group = [r for r in rows if r["domain"] == domain]
        values[domain] = np.array([
            np.mean([r["local_overlap"][-1] for r in group if r["example"] == ex])
            for ex in sorted({r["example"] for r in group})
        ])
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(2000):
        wf = rng.choice(values["wf"], len(values["wf"]), replace=True).mean()
        ra = rng.choice(values["ra"], len(values["ra"]), replace=True).mean()
        draws.append(wf / ra)
    return {"estimate": float(values["wf"].mean() / values["ra"].mean()),
            "example_bootstrap_95_percentile": np.quantile(draws, [0.025, 0.975]).tolist()}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", required=True)
    parser.add_argument("--update", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--examples", type=int, default=8, help="examples per domain")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    started = time.time()
    fp32_exact()
    data = torch.load(args.states, map_location="cpu", weights_only=False)
    states = []
    for domain in DOMAINS:
        pool = [s for s in data["states"] if s["domain"] == domain
                and s["kind"] == "grid" and s["draw"] == 0 and s["t"] in (0.5, 1.0)]
        picks = set(random.Random(0).sample(sorted({s["example"] for s in pool}), args.examples))
        states.extend(s for s in pool if s["example"] in picks)
    model, _ = load_model(args.update, "float32")
    params = dict(model.named_parameters())
    base = {n: p.detach().to(torch.bfloat16) for n, p in params.items()}
    delta = load_file(os.path.join(args.update, "delta.safetensors"), device="cuda")
    assert params.keys() == delta.keys()
    with open(os.path.join(args.update, "meta.json")) as f:
        meta = json.load(f)
    meta.update(states=args.states, update=args.update, examples_per_domain=args.examples,
                seed=0, centers=CENTERS, widths=WIDTHS, scales=SCALES, alphas=ALPHAS,
                gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                position_weighting="mean masked non-EOS positions per state; equal states",
                state_distribution="equal examples; t=0.5,1.0; draw=0; fixed reference answers",
                precision="BF16 saved base/delta; FP32 model and perturbations; TF32 off; FP64 log probabilities",
                scope="one reconstructed recorded update, not the full training path")
    rows = []

    def save(complete):
        output = {"meta": {**meta, "complete": complete, "elapsed_seconds": time.time() - started},
                  "rows": rows, "summary": summarize(rows, meta["delta_norm_bf16"])}
        if complete:
            output["wf_ra_overlap_ratio"] = ratio_bootstrap(rows)
        with open(args.out + ".tmp", "w") as f:
            json.dump(output, f, indent=2, allow_nan=False)
        os.replace(args.out + ".tmp", args.out)
        return output

    for indices, ids, attn, mask in batches(states, args.batch_size):
        predictions = {}
        for alpha in ALPHAS:
            for name, param in params.items():
                param.copy_(base[name].float().add_(delta[name].float(), alpha=alpha))
            logits = masked_logits(model, ids, attn, mask, data["vocab_size"])
            predictions[alpha] = [
                z[states[i]["content"].cuda()].double().log_softmax(-1)
                for i, z in zip(indices, logits)
            ]
            del logits
        for j, i in enumerate(indices):
            state = states[i]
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
                    values.append(float((predictions[center][j].exp()
                                         * derivative.square()).sum(-1).mean()))
                path_overlap.append(values)
            rows.append({
                **{key: state[key] for key in ("domain", "example", "index", "cluster", "t", "draw")},
                "n_content": int(state["content"].sum()),
                "p_base": float(p0.gather(-1, target).mean()),
                "p_next": float(p1.gather(-1, target).mean()),
                "tv": float(0.5 * (p1 - p0).abs().sum(-1).mean()),
                "local_kl": local_kl, "local_overlap": local_overlap,
                "path_overlap": path_overlap,
            })
        del predictions
        save(False)
        print(f"{len(rows)}/{len(states)} states; elapsed={time.time() - started:.1f}s", flush=True)
    output = save(True)
    print(json.dumps({"summary": output["summary"],
                      "wf_ra_overlap_ratio": output["wf_ra_overlap_ratio"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
