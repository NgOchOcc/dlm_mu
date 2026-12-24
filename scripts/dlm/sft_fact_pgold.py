"""p(gold) on fact tokens (sdu_behavior.py definition) for finetuned checkpoints, on forget10 + retain_perturbed.
States: the response block (answer + EOS pad) masked i.i.d. with prob t, --draws draws per t < 1, and `facts` = only the
fact tokens masked. Token-level mean p(gold) and argmax accuracy. Writes <out>/<name>.json per model and summary.md.
--own: gold = the model's own greedy answer (configs/generation/dlm_default.yaml), adds real_authors + world_facts;
<set>_known keeps real-world answers that contain the TOFU gold answer. --system: system prompt for generation and probing.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sdu_behavior import FUNC, ROOT, Shim, batches, forward, frags, prepare, table  # noqa: E402
from data.qa import QADataset  # noqa: E402
from model import get_model  # noqa: E402

SETS = {"forget": "forget10", "retain": "retain_perturbed"}
REAL = {"real_authors": "real_authors_perturbed", "world_facts": "world_facts_perturbed"}
TS = [0.25, 0.5, 0.75, 0.9, 1.0]


def generate(model, tok, questions, bs, tmpl):
    from dllm.core.samplers import MDLMSampler, MDLMSamplerConfig
    from evals.metrics.dlm_rwku import _build_prompt_ids
    from evals.metrics.dlm_utils import _build_scheduler, derive_stop_token_ids
    cfg = MDLMSamplerConfig(**OmegaConf.to_container(OmegaConf.load(ROOT / "configs/generation/dlm_default.yaml")),
                            right_shift_logits=False)
    sampler = MDLMSampler(model=model, tokenizer=tok, scheduler=_build_scheduler("LinearAlphaScheduler"))
    stops = torch.tensor(sorted(derive_stop_token_ids(tok)))
    out = []
    for s in range(0, len(questions), bs):
        prompts = [_build_prompt_ids(tok, tmpl, q).cuda() for q in questions[s:s + bs]]
        for p, seq in zip(prompts, sampler.sample(prompts, config=cfg)):
            g = seq[len(p):len(p) + cfg.max_new_tokens].cpu()
            cut = torch.isin(g, stops).nonzero()
            out.append(tok.decode(g[:cut[0, 0]] if len(cut) else g, skip_special_tokens=True).strip())
    return out


@torch.no_grad()
def probe(path, draws, bs, own, system):
    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": path, "torch_dtype": "bfloat16"}}))
    model.cuda().eval()
    shim, gen = Shim(tok), torch.Generator().manual_seed(0)
    tmpl = {"apply_chat_template": True, "system_prompt": system}
    raw = {k: QADataset({"path": "locuslab/TOFU", "name": v, "split": "train"}, tmpl, tok, max_length=512)
           for k, v in ({**SETS, **REAL} if own else SETS).items()}
    gens, known = {}, {}
    if own:
        for k, ds in raw.items():
            gens[k] = generate(model, tok, ds.data["question"], bs, tmpl)
            known[k] = [k in REAL and a.lower() in g.lower() for a, g in zip(ds.data["answer"], gens[k])]
            ds.data, ds.answer_key = ds.data.add_column("own", gens[k]), "own"
            print(k, "generated", flush=True)
    df = Counter(w for ds in raw.values() for r in ds.data for w in set(frags(r[ds.answer_key])))
    template = {w for w, c in df.items() if c >= 0.1 * sum(len(ds) for ds in raw.values())} - FUNC

    states = []
    for s, ds in raw.items():
        for i in range(len(ds)):
            ex = prepare(shim, ds, i, template)
            fact = torch.zeros_like(ex["block"])
            fact[[p for p, g in ex["group"].items() if g == "fact"]] = True
            masks = [("facts", fact)] + [(f"t{t:g}", (torch.rand(len(fact), generator=gen) < t) & ex["block"])
                                         for t in TS for _ in range(draws if t < 1 else 1)]
            states += [dict(set=s, cond=c, known=bool(known and known[s][i]), ids=ex["ids"], attn=ex["attn"],
                            pos=m & fact, noised=torch.where(m, tok.mask_token_id, ex["ids"]))
                       for c, m in masks if (m & fact).any()]

    rows = []
    for idx, ids, attn, mask in batches(states, bs):
        gold = torch.cat([states[k]["ids"][states[k]["pos"]] for k in idx]).cuda()
        lp, _ = forward(model, ids, attn, mask, len(tok))
        p, acc = lp.gather(-1, gold[:, None])[:, 0].exp(), (lp.argmax(-1) == gold).float()
        j = 0
        for k in idx:
            n = int(states[k]["pos"].sum())
            rows.append(dict(set=states[k]["set"], cond=states[k]["cond"], known=states[k]["known"], n=n,
                             p_gold=p[j:j + n].sum().item(), acc=acc[j:j + n].sum().item()))
            j += n
    return dict(path=path, system=system, rows=rows, gens=gens, known={k: sum(v) / len(v) for k, v in known.items() if k in REAL})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=model_dir")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--own", action="store_true")
    ap.add_argument("--system", default=None, help="system prompt for generation and probing")
    ap.add_argument("--out", default="saves/prob_analysis/sft_overfit")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in args.models:
        name, path = spec.split("=", 1)
        if not (out / f"{name}.json").exists():
            (out / f"{name}.json").write_text(json.dumps(probe(path, args.draws, args.bs, args.own, args.system)))
            torch.cuda.empty_cache()
            print(name, path, flush=True)

    res = {f.stem: json.loads(f.read_text()) for f in sorted(out.glob("*.json"))}
    d = pd.concat([pd.DataFrame(r["rows"]).assign(model=m) for m, r in res.items()])
    if "known" in d:
        d = pd.concat([d, d[d["known"] == True].assign(set=lambda x: x["set"] + "_known")])  # noqa: E712
    g = d.groupby(["set", "cond", "model"])[["n", "p_gold", "acc"]].sum()
    g["p_gold"], g["acc"] = g["p_gold"] / g["n"], g["acc"] / g["n"]
    order = {c: i for i, c in enumerate(["facts"] + [f"t{t:g}" for t in TS])}
    lines = ["# p(gold) on fact tokens", "",
             *(f"- {m}: {r['path']} system={r.get('system')!r} known={r.get('known')}" for m, r in res.items()), ""]
    for col in ("p_gold", "acc"):
        piv = g[col].unstack("model").reset_index().sort_values(["set", "cond"], key=lambda c: c.map(order).fillna(c))
        lines += [f"## {col}", table(piv), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
