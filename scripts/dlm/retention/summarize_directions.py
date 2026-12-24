"""Aggregate matched controls; bootstrap probes conditional on three directions.

The same sampled probe clusters are reused across seeds and methods. Forget
clusters are authors; other domains use the saved example clusters. This does
not estimate uncertainty over new training runs or decoder trajectories.
"""

import argparse
import json

import numpy as np

from compare_loss_directions import DOMAINS, METHODS


METRICS = ["overlap", "forget_rate", "utility_change", "tv", "nll_change", "accuracy_change"]


def row_value(row, metric):
    if metric == "overlap":
        return row["local_overlap"][-1]
    if metric == "forget_rate":
        return -row["gold_logp_slope"][-1]
    if metric == "utility_change":
        return row["p_next"] - row["p_base"]
    if metric == "nll_change":
        return row["logp_base"] - row["logp_next"]
    if metric == "accuracy_change":
        return row["acc_next"] - row["acc_base"]
    return row[metric]


def estimate(point, reps):
    return {"estimate": float(point), "ci95": np.quantile(reps, [0.025, 0.975]).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.input) as f:
        data = json.load(f)
    assert data["meta"]["complete"]
    seeds = data["meta"]["seeds"]
    results = {(r["method"], r["seed"]): r for r in data["results"]}
    assert set(results) == {(m, s) for m in METHODS for s in seeds}
    reference = results[(METHODS[0], seeds[0])]["rows"]
    rng = np.random.default_rng(0)
    example_ids, weights = {}, {}
    for domain in DOMAINS:
        clusters = {r["example"]: r["cluster"] for r in reference if r["domain"] == domain}
        examples = sorted(clusters)
        unique_clusters = sorted(set(clusters.values()))
        membership = np.array([[clusters[e] == c for e in examples] for c in unique_clusters], dtype=float)
        draws = rng.integers(len(unique_clusters), size=(10000, len(unique_clusters)))
        counts = np.stack([(draws == j).sum(1) for j in range(len(unique_clusters))], axis=1)
        w = counts @ membership
        weights[domain] = w / w.sum(1, keepdims=True)
        example_ids[domain] = examples

    points, reps = {}, {}
    output = {"source": args.input, "bootstrap": {
        "resamples": 10000, "seed": 0,
        "unit": "saved clusters (forget: author; other domains: example), two t states kept together",
        "paired": "same probe resamples for all methods and seeds; independent domains",
        "scope": "conditional on three sampled initial-gradient directions, not training-run uncertainty",
    }, "methods": {}, "diru_vs_controls": {}}
    for method in METHODS:
        points[method], reps[method] = {}, {}
        for domain in DOMAINS:
            points[method][domain], reps[method][domain] = {}, {}
            for metric in METRICS:
                values = []
                for seed in seeds:
                    rows = results[(method, seed)]["rows"]
                    by_example = {}
                    for row in rows:
                        if row["domain"] == domain:
                            by_example.setdefault(row["example"], []).append(row_value(row, metric))
                    assert sorted(by_example) == example_ids[domain]
                    assert all(len(v) == 2 for v in by_example.values())
                    values.append([np.mean(by_example[e]) for e in example_ids[domain]])
                values = np.array(values)
                points[method][domain][metric] = values.mean(1)
                reps[method][domain][metric] = values @ weights[domain].T
        p, b = points[method], reps[method]
        domain_summary = {d: {k: estimate(p[d][k].mean(), b[d][k].mean(0)) for k in METRICS} for d in DOMAINS}
        domain_summary["wf_retain_overlap_ratio"] = estimate(
            p["wf"]["overlap"].mean() / p["retain"]["overlap"].mean(),
            b["wf"]["overlap"].mean(0) / b["retain"]["overlap"].mean(0))
        domain_summary["wf_retain_tv_ratio"] = estimate(
            p["wf"]["tv"].mean() / p["retain"]["tv"].mean(),
            b["wf"]["tv"].mean(0) / b["retain"]["tv"].mean(0))
        domain_summary["wf_retain_utility_difference"] = estimate(
            (p["wf"]["utility_change"] - p["retain"]["utility_change"]).mean(),
            (b["wf"]["utility_change"] - b["retain"]["utility_change"]).mean(0))
        rate = p["forget"]["forget_rate"]
        domain_summary["per_seed"] = [{
            "seed": seed, "forget_rate": float(rate[j]),
            "wf_retain_overlap_ratio": float(p["wf"]["overlap"][j] / p["retain"]["overlap"][j]),
            "training_loss_before": results[(method, seed)]["loss_before"],
            "training_loss_after": results[(method, seed)]["loss_after"],
        } for j, seed in enumerate(seeds)]
        domain_summary["fisher_per_forgetting_squared"] = {
            d: (p[d]["overlap"] / rate ** 2).tolist() if np.all(rate > 0) else None
            for d in ("wf", "retain")}
        domain_summary["fd_checks"] = {d: {
            "relative_width_change_per_seed": [
                results[(method, s)]["summary"][d]["local_overlap"][-1]
                / results[(method, s)]["summary"][d]["local_overlap"][-2] - 1 for s in seeds],
            "kl_quadratic_per_seed": [results[(method, s)]["summary"][d]["kl_quadratic_ratio"] for s in seeds],
        } for d in DOMAINS}
        output["methods"][method] = domain_summary

    for method in METHODS[1:]:
        comparison = {}
        for domain in ("wf", "retain"):
            comparison[domain + "_overlap_ratio"] = estimate(
                points["diru"][domain]["overlap"].mean() / points[method][domain]["overlap"].mean(),
                reps["diru"][domain]["overlap"].mean(0) / reps[method][domain]["overlap"].mean(0))
            comparison[domain + "_utility_difference"] = estimate(
                (points["diru"][domain]["utility_change"] - points[method][domain]["utility_change"]).mean(),
                (reps["diru"][domain]["utility_change"] - reps[method][domain]["utility_change"]).mean(0))
            pd = points["diru"]["forget"]["forget_rate"]
            pc = points[method]["forget"]["forget_rate"]
            comparison[domain + "_forgetting_normalized_ratio_per_seed"] = (
                ((points["diru"][domain]["overlap"] / pd ** 2)
                 / (points[method][domain]["overlap"] / pc ** 2)).tolist()
                if np.all(pd > 0) and np.all(pc > 0) else None)
        output["diru_vs_controls"][method] = comparison
    output["gradient_decomposition"] = []
    for seed in seeds:
        nd = results[("diru", seed)]["gradient_norm"]
        nc = results[("counterfactual", seed)]["gradient_norm"]
        ns = results[("suppression", seed)]["gradient_norm"]
        output["gradient_decomposition"].append({
            "seed": seed,
            "counterfactual_to_suppression_norm_ratio": nc / ns,
            "diru_suppression_cosine_from_norms": (nd ** 2 + ns ** 2 - nc ** 2) / (2 * nd * ns),
        })
    with open(args.out, "w") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
    for method, result in output["methods"].items():
        print(method, json.dumps({
            "wf_retain_ratio": result["wf_retain_overlap_ratio"],
            "forget_rate": result["forget"]["forget_rate"],
            "wf_delta_U": result["wf"]["utility_change"],
            "retain_delta_U": result["retain"]["utility_change"],
            "normalized": result["fisher_per_forgetting_squared"],
        }))
    print("DiRU vs controls", json.dumps(output["diru_vs_controls"], indent=2))


if __name__ == "__main__":
    main()
