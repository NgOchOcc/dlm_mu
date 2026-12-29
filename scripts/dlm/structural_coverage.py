"""Coverage of retain structural sensitivity by forget structural sensitivity along SDU update directions.

Directions d (unit norm): d_actual = theta_N - theta_0 of --run, and d_k = grad L_SDU(theta_0; B_k) on random forget
minibatches B_k, from the trainer's own loss (at theta_0 the student is the teacher). Positions c: masked answer
positions (no copies, EOS or terminator) at t in TIMES whose gold token has s_t = 0 under theta_0 with the MC top-K
query mask. u(c) = h/|h| of the final (post ln_f) hidden state; g_k(c) = J(c) d_k exactly by forward-mode AD in fp32
with TF32 off. Writes states.pt, jvp/<direction>.pt, directions.csv and summary.md.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from safetensors.torch import load_file
from torch.func import functional_call, jvp
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from data.collators import DataCollatorForSupervisedDataset  # noqa: E402
from data.qa import QADataset  # noqa: E402
from dllm.core.schedulers import make_alpha_scheduler  # noqa: E402
from model import get_model  # noqa: E402
from sdu_behavior import batches, table  # noqa: E402
from trainer.dlm.unlearn.sdu import DiffusionSDU, _load_cache  # noqa: E402

SETS = {"forget": "forget10", "retain": "retain_perturbed", "ra": "real_authors_perturbed",
        "wf": "world_facts_perturbed"}
TIMES = [0.2, 0.4, 0.6, 0.8]
PASSES = 32


class Shim(DiffusionSDU):
    def __init__(self, tok, model, beta, beta_power, beta_t_min, query_fact_weight, preservation_weight):
        self.processing_class, self.ref_model = tok, model
        self.beta, self.beta_power, self.beta_t_min = beta, beta_power, beta_t_min
        self.query_fact_weight, self.preservation_weight = query_fact_weight, preservation_weight
        self.mask_id, self.pad_id, self.vocab_size = tok.mask_token_id, tok.pad_token_id, len(tok)
        self.eos_pad_to, self.right_shift_logits = 128, False
        self.scheduler, self.time_epsilon = make_alpha_scheduler("LinearAlphaScheduler"), 1e-3


@torch.no_grad()
def gold_logp(model, ids, attn, pos, gold, V):
    logits = model(input_ids=ids.cuda(), attention_mask=attn.cuda()).logits[pos.cuda()][:, :V]
    return F.log_softmax(logits.float(), -1).gather(-1, gold.cuda()[:, None])[:, 0].cpu()


def build_states(model, shim, data, caches, collate, args, gen):
    tok, V = shim.processing_class, shim.vocab_size
    term = shim._get_terminator_tensor(torch.device("cpu"))
    states = []
    for name, ds in data.items():
        shim._sdu_cache = caches[name]
        for t in TIMES:
            need = args.positions // len(TIMES)
            order = [i for _ in range(PASSES) for i in torch.randperm(len(ds), generator=gen).tolist()]
            for start in range(0, len(order), args.bs):
                if need == 0:
                    break
                b = collate([ds[i] for i in order[start:start + args.bs]])
                ids, labels, attn = shim._extend_response_with_eos(b["input_ids"], b["labels"], b["attention_mask"])
                shim._current_index = b["index"]
                answer = labels != -100
                query = shim.query_fact_mask(ids, answer, attn)
                copy = shim.response_query_fact_mask(ids, answer, query)
                stops = (ids == tok.eos_token_id) | torch.isin(ids, term)
                masked = (torch.rand(ids.shape, generator=gen) < t) & answer
                noised = torch.where(masked, tok.mask_token_id, ids)
                cand = masked & answer & ~copy & ~stops
                if not cand.any():
                    continue
                s = gold_logp(model, noised, attn, cand, ids[cand], V) - gold_logp(
                    model, torch.where(query | copy, tok.mask_token_id, noised), attn, cand, ids[cand], V)
                structural = torch.zeros_like(cand)
                structural[cand] = s.clamp_min(0) == 0
                for r in range(len(ids)):
                    p = structural[r].nonzero()[:, 0]
                    if not len(p) or not need:
                        continue
                    p = p[torch.randperm(len(p), generator=gen)[:min(args.per_state, need)]].sort().values
                    n = int(attn[r].nonzero().max()) + 1
                    pos = torch.zeros(n, dtype=torch.bool)
                    pos[p] = True
                    states.append(dict(set=name, t=t, index=int(b["index"][r]), noised=noised[r, :n],
                                       attn=attn[r, :n], pos=pos, positions=p.tolist(),
                                       tokens=[tok.decode([int(ids[r, q])]) for q in p]))
                    need -= len(p)
            print(name, t, "short by", need, flush=True)
    return states


@torch.no_grad()
def directional(model, states, bs):
    """J(c) d for every state position, with d stored in p.grad."""
    primals = {n: p.detach() for n, p in model.named_parameters()}
    tangents = {n: p.grad for n, p in model.named_parameters()}
    res = [None] * len(states)
    with sdpa_kernel(SDPBackend.MATH):
        for idx, ids, attn, mask in batches(states, bs):
            def u(prm):
                h = functional_call(model, prm, (), {"input_ids": ids, "attention_mask": attn,
                                                     "output_hidden_states": True}).hidden_states[-1]
                return F.normalize(h[mask].float(), dim=-1)
            du = jvp(u, (primals,), (tangents,))[1]
            for k, g in zip(idx, du.split(mask.sum(1).tolist())):
                res[k] = g
    return torch.cat(res)


def normalize_grads(params):
    norm = torch.stack([p.grad.norm() for p in params.values()]).double().norm().item()
    for p in params.values():
        p.grad.div_(norm)
    return norm


def actual_direction(params, run):
    theta = {}
    for f in sorted(glob.glob(f"{run}/model*.safetensors")):
        theta.update(load_file(f))
    for n, p in params.items():
        p.grad = theta.pop(n).cuda().float() - p.detach()
    return normalize_grads(params)


def sdu_direction(model, shim, ds, collate, idx, micro):
    for s in range(0, len(idx), micro):
        b = {k: v.cuda() for k, v in collate([ds[i] for i in idx[s:s + micro]]).items()}
        (shim.compute_loss(model, {"forget": b}) * len(idx[s:s + micro]) / len(idx)).backward()
    return normalize_grads(dict(model.named_parameters()))


def summarize(out, states, names):
    sets = pd.Series([st["set"] for st in states for _ in st["positions"]])
    ts = pd.Series([st["t"] for st in states for _ in st["positions"]])
    J = torch.stack([torch.load(out / "jvp" / f"{n}.pt")["g"] for n in names], -1).double()
    norms = J.norm(dim=1)
    rows = []
    for s in SETS:
        for t in TIMES + ["all"]:
            keep = torch.tensor(((sets == s) & ((ts == t) | (t == "all"))).values)
            for k, n in enumerate(names):
                x = norms[keep, k]
                rows.append(dict(direction=n, set=s, t=t, n=len(x), rms=x.pow(2).mean().sqrt().item(), max=x.max().item()))
    per = pd.DataFrame(rows)
    per.to_csv(out / "directions.csv", index=False)

    jf = J[torch.tensor((sets == "forget").values)]
    flat_f = jf.reshape(-1, len(names))
    proj = torch.linalg.pinv(flat_f) @ flat_f
    gf = flat_f.T @ flat_f / len(jf)
    li = torch.linalg.inv(torch.linalg.cholesky(gf))
    alls = per[per.t == "all"].set_index(["set", "direction"])
    summary = []
    for s in [s for s in SETS if s != "forget"]:
        jr = J[torch.tensor((sets == s).values)]
        flat_r = jr.reshape(-1, len(names))
        gr = flat_r.T @ flat_r / len(jr)
        c_max = alls["max"].loc[s] / alls["max"].loc["forget"]
        c_rms = alls["rms"].loc[s] / alls["rms"].loc["forget"]
        summary.append({"set": s, "n_f": len(jf), "n_r": len(jr), "rank J_f": int(torch.linalg.matrix_rank(flat_f)),
                        "E_cov": ((flat_r - flat_r @ proj).norm() / flat_r.norm()).item(),
                        "C_hat (max)": c_max.max(), "C_hat (rms)": c_rms.max(),
                        "median C_k (rms)": c_rms.drop("actual").median(),
                        "C_actual (max)": c_max["actual"], "C_actual (rms)": c_rms["actual"],
                        "C* (rms, span D)": torch.linalg.eigvalsh(li @ gr @ li.T).max().sqrt().item()})
    act = per[per.direction == "actual"].astype({"t": str}).pivot(index="t", columns="set", values="rms")[list(SETS)].reset_index()
    act.columns = ["t"] + [f"rms |J d_actual| {s}" for s in SETS]
    meta = json.loads((out / "args.json").read_text())
    text = "\n".join([
        f"# Structural coverage along SDU update directions\n\nrun: {meta['run']}\nK={meta['k']} beta={meta['beta']} query_fact={meta['query_fact_weight']} "
        f"preservation={meta['preservation_weight']} directions: actual + {len(names) - 1} minibatch "
        f"gradients (B={meta['batch']})\n",
        "## Coverage and sensitivity constants (C = retain / forget)", table(pd.DataFrame(summary)), "",
        "## |J(c) d_actual| by timestep", table(act), ""])
    (out / "summary.md").write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="saves/finetune/tofu_LLaDA-8B-Instruct_retain100_50epochs")
    ap.add_argument("--run", required=True, help="SDU unlearned model dir (theta_N)")
    ap.add_argument("--k", type=int, required=True, help="MC top-K%% of the run; caches saves/sdu_cache/llada_<set>_topk<K>.json")
    ap.add_argument("--beta", type=float, required=True)
    ap.add_argument("--beta-power", type=float, required=True, help="0 = constant beta")
    ap.add_argument("--beta-t-min", type=float, default=0.1)
    ap.add_argument("--query-fact-weight", type=float, required=True)
    ap.add_argument("--preservation-weight", type=float, required=True)
    ap.add_argument("--directions", type=int, default=32, help="minibatch gradient directions")
    ap.add_argument("--batch", type=int, default=64, help="forget minibatch size (training global batch)")
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--positions", type=int, default=512, help="structural positions per set, split over TIMES")
    ap.add_argument("--per-state", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "jvp").mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False

    model, tok = get_model(OmegaConf.create({"model_type": "dlm", "model_args": {
        "pretrained_model_name_or_path": args.teacher, "torch_dtype": "float32"}}))
    model.cuda().eval()
    shim = Shim(tok, model, args.beta, args.beta_power, args.beta_t_min, args.query_fact_weight, args.preservation_weight)
    collate = DataCollatorForSupervisedDataset(tok, padding_side="right", index="index")
    tmpl = {"apply_chat_template": True, "system_prompt": None}
    data = {k: QADataset({"path": "locuslab/TOFU", "name": v, "split": "train"}, tmpl, tok, max_length=512)
            for k, v in SETS.items()}
    caches = {k: _load_cache(f"saves/sdu_cache/llada_{v}_topk{args.k}.json") for k, v in SETS.items()}

    if not (out / "states.pt").exists():
        states = build_states(model, shim, data, caches, collate, args, torch.Generator().manual_seed(args.seed))
        torch.save(states, out / "states.pt")
    states = torch.load(out / "states.pt")
    print({s: sum(len(st["positions"]) for st in states if st["set"] == s) for s in SETS}, flush=True)

    params = dict(model.named_parameters())
    shim._sdu_cache = caches["forget"]
    names = ["actual"] + [f"grad{k:02d}" for k in range(1, args.directions + 1)]
    for k, name in enumerate(names):
        f = out / "jvp" / f"{name}.pt"
        if f.exists():
            continue
        if k == 0:
            norm = actual_direction(params, args.run)
        else:
            torch.manual_seed(args.seed + k)
            idx = torch.randperm(len(data["forget"]), generator=torch.Generator().manual_seed(args.seed + k))
            norm = sdu_direction(model, shim, data["forget"], collate, idx[:args.batch].tolist(), args.micro)
        g = directional(model, states, args.bs).cpu()
        model.zero_grad(set_to_none=True)
        torch.save({"g": g, "norm": norm}, f)
        print(name, f"|grad|={norm:.4g}", f"rms|g|={g.norm(dim=1).pow(2).mean().sqrt():.4g}", flush=True)
    summarize(out, states, names)


if __name__ == "__main__":
    main()
